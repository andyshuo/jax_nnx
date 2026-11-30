"""PPO update step and loop shared by every variant.

The variants differ only in their objective (``loss_fn``), the extra coefficients
that objective takes, and the extra metrics they report. :func:`train_step` and
:func:`train` accept those as arguments, so the noisy PPO machinery -- GAE,
minibatching, clipping, early stopping and the common metric dict -- exists once.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import cache, partial
from typing import Any

import einops
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax import NamedSharding
from jax.sharding import PartitionSpec as P
from tqdm import tqdm

from shared.compat import make_optimizer, optimizer_update
from shared.ppo import (
    compute_advantages_and_target_returns,
    compute_clipfracs,
    compute_explained_variance,
)

sg = jax.lax.stop_gradient


def get_optimizer(config, agent):
    """Adam with global-norm clipping over ``agent``'s parameters.

    The previous signature was ``get_optimizer(config)`` and referenced an
    undefined global ``agent``, so every call raised ``NameError``.
    """
    tc = config.training_config
    learning_rate = tc.learning_rate
    if tc.anneal_lr:
        minibatches = max(1, tc.batch_size // max(1, tc.minibatch_size))
        learning_rate = optax.linear_schedule(
            init_value=tc.learning_rate,
            end_value=0.0,
            transition_steps=max(1, tc.num_iterations * tc.update_epochs * minibatches),
        )

    return make_optimizer(
        agent,
        optax.chain(
            optax.clip_by_global_norm(tc.max_grad_norm),
            optax.adam(learning_rate=learning_rate, eps=1e-5),
        ),
    )


@cache
def _compiled_train_step(loss_fn: Callable):
    """Compile the jitted step once per variant objective.

    ``norm_adv`` and ``clip_vloss`` stay the only static argument names, exactly
    as in the per-variant copies this loop replaces.
    """

    @partial(jax.jit, static_argnames=('norm_adv', 'clip_vloss'))
    def step(graphdef, state, batch, clip_coef, ent_coef, vf_coef, norm_adv, clip_vloss, coefficients):
        agent, optimizer = nnx.merge(graphdef, state)
        (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(
            agent,
            batch,
            clip_coef,
            ent_coef,
            vf_coef,
            *coefficients,
            norm_adv=norm_adv,
            clip_vloss=clip_vloss,
        )
        optimizer_update(optimizer, agent, grads)
        return loss, nnx.state((agent, optimizer)), aux

    return step


def train_step(
    graphdef,
    state,
    batch,
    clip_coef,
    ent_coef,
    vf_coef,
    norm_adv,
    clip_vloss,
    *,
    loss_fn: Callable,
    coefficients: Sequence[Any] = (),
):
    """One PPO gradient step with the variant's objective and coefficients.

    ``coefficients`` are forwarded positionally to ``loss_fn`` between ``vf_coef``
    and ``norm_adv`` -- the slot where each variant adds its own objective
    weights. ``loss_fn`` selects a compiled step without a global objective.
    """
    step = _compiled_train_step(loss_fn)
    return step(graphdef, state, batch, clip_coef, ent_coef, vf_coef, norm_adv, clip_vloss, tuple(coefficients))


def train(
    graphdef,
    state,
    data,
    mesh,
    config,
    rng,
    logger: Any | None = None,
    *,
    loss_fn: Callable,
    coefficients: Sequence[Any] = (),
    get_value_fn: Callable,
    read_aux: Callable[[Any], tuple[Any, Any, Any, Any, Any]],
    extra_metrics: Callable[[Any], Mapping[str, Any]] | None = None,
):
    """Run PPO update epochs over one rollout and return finite metrics.

    ``loss_fn`` and ``coefficients`` select the variant objective, and
    ``get_value_fn`` is its jitted value call. ``read_aux`` maps a ``loss_fn``'s
    auxiliary tuple onto the five PPO scalars
    ``(pg_loss, v_loss, entropy_loss, logratio, ratio)``. When ``extra_metrics``
    is given, it is called once with the final auxiliary tuple to add the
    variant's own metric keys (the VAE reconstruction image, for example).
    """
    del logger  # logged by the caller; kept for a uniform signature across variants
    tc = config.training_config

    # Only the observations are big enough to be worth sharding. The (num_steps,
    # num_envs) scalars stay replicated: GAE shifts, concatenates and reshapes them
    # into (num_steps * num_envs,), and merging a sharded axis into a flat axis is
    # not a valid reshape. The original code sharded the *step* axis here, which
    # both mis-named the batch and broke the bootstrap row.
    env_sharding = NamedSharding(mesh, P('batch'))
    replicated = NamedSharding(mesh, P())

    next_value = get_value_fn(graphdef, state, jax.device_put(data['next_obs'], env_sharding))
    next_value = einops.rearrange(next_value, 'b 1 -> b')
    next_value = jax.device_put(next_value, replicated)

    b_advantages, b_returns = compute_advantages_and_target_returns(
        jax.device_put(data['next_done'], replicated),
        next_value,
        jax.device_put(data['dones'], replicated),
        jax.device_put(data['values'], replicated),
        jax.device_put(data['rewards'], replicated),
        gamma=tc.gamma,
        gae_lambda=tc.gae_lambda,
    )
    b_advantages, b_returns = sg(b_advantages), sg(b_returns)

    b_obs = einops.rearrange(data['obs'], 'b l ... -> (b l) ...')
    b_actions = einops.rearrange(data['actions'], 'b l ... -> (b l) ...')
    b_logprobs = einops.rearrange(data['logprobs'], 'b l -> (b l)')
    b_advantages = einops.rearrange(b_advantages, 'b l -> (b l)')
    b_returns = einops.rearrange(b_returns, 'b l -> (b l)')
    b_values = einops.rearrange(data['values'], 'b l -> (b l)')

    b_inds = np.arange(tc.batch_size)
    clipfracs = []
    aux = None

    for _ in tqdm(range(tc.update_epochs), desc='update epochs', leave=False):
        np.random.shuffle(b_inds)
        for start in range(0, tc.batch_size, tc.minibatch_size):
            mb_inds = b_inds[start : start + tc.minibatch_size]
            mbatch = {
                'mb_obs': b_obs[mb_inds],
                'mb_actions': b_actions[mb_inds],
                'mb_logprobs': b_logprobs[mb_inds],
                'mb_advantages': b_advantages[mb_inds],
                'mb_returns': b_returns[mb_inds],
                'mb_values': b_values[mb_inds],
                'rng': rng,
            }
            # Replicated on purpose: JAX >= 0.7 requires explicit ``out_sharding``
            # for conv gradients over a sharded batch, which Flax's layers do not
            # expose, so a data-parallel update is not expressible here. Only the
            # rollout forward pass is sharded.
            mbatch = jax.device_put(mbatch, NamedSharding(mesh, P()))
            loss, state, aux = train_step(
                graphdef,
                state,
                mbatch,
                tc.clip_coef,
                tc.ent_coef,
                tc.vf_coef,
                tc.norm_adv,
                tc.clip_vloss,
                loss_fn=loss_fn,
                coefficients=coefficients,
            )
            pg_loss, v_loss, entropy_loss, logratio, ratio = read_aux(aux)
            for name, value in {
                'loss': loss,
                'v_loss': v_loss,
                'pg_loss': pg_loss,
                'entropy_loss': entropy_loss,
            }.items():
                assert jnp.isfinite(value), f'Losses/{name} is not finite'
            old_approx_kl, approx_kl, cf = compute_clipfracs(ratio, logratio, tc.clip_coef)
            clipfracs.append(cf)
            # cleanrl-style early stop: stop minibatching once the policy moved
            # further than 1.5x the configured KL budget.
            if tc.target_kl is not None and float(approx_kl) > 1.5 * tc.target_kl:
                break

    if aux is None:
        raise ValueError(
            f'no minibatch was processed (batch_size={tc.batch_size}, '
            f'minibatch_size={tc.minibatch_size}); check the training config'
        )

    metrics = {
        'Losses/loss': loss,
        'Losses/v_loss': v_loss,
        'Losses/pg_loss': pg_loss,
        'Losses/entropy_loss': entropy_loss,
        'Losses/old_approx_kl': old_approx_kl,
        'Losses/approx_kl': approx_kl,
        'Losses/clipfracs': np.mean(clipfracs),
        'Losses/explained_var': compute_explained_variance(b_values, b_returns),
    }
    if extra_metrics is not None:
        metrics.update(extra_metrics(aux))
    for key, value in metrics.items():
        if 'Images' not in key:
            assert jnp.isfinite(value), f'{key} is not finite'
    return loss, state, metrics
