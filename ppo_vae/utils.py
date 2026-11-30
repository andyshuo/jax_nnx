"""Training utilities for the VAE-encoder PPO variant.

Only the VAE objective and its extra metrics live here. The rollout, update loop
and optimizer are shared; this module binds them to :func:`loss_fn` with the
reconstruction/KL coefficients and re-exports the public names.
"""

from typing import Any

import einops
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from shared.ppo import (
    compute_advantages_and_target_returns,
    compute_clipfracs,
    compute_explained_variance,
    compute_kl_loss,
    compute_policy_loss,
    compute_ratio,
    compute_vae_loss,
    compute_value_loss,
)
from shared.rollout import env_step as _env_step
from shared.update import get_optimizer as _get_optimizer
from shared.update import train as _train
from shared.update import train_step as _train_step

f32 = jnp.float32


# --------------------------------------------------------------------------- #
# Model calls
# --------------------------------------------------------------------------- #
@jax.jit
def get_action_and_value(graphdef, state, obs, rng):
    """Run the agent's action/value head under JIT (also returns the VAE terms)."""
    agent, _ = nnx.merge(graphdef, state)
    return agent.get_action_and_value(obs, rng)


@jax.jit
def get_value(graphdef, state, obs):
    """Run the agent's critic under JIT."""
    agent, _ = nnx.merge(graphdef, state)
    return agent.get_value(obs)


@jax.jit
def get_greedy_action(graphdef, state, obs):
    """Run the agent's deterministic policy under JIT."""
    agent, _ = nnx.merge(graphdef, state)
    return agent.act_greedy(obs)


# --------------------------------------------------------------------------- #
# Objective
# --------------------------------------------------------------------------- #
def loss_fn(
    agent,
    batch,
    clip_coef=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    recon_coef=1.0,
    kl_coef=1.0,
    norm_adv=True,
    clip_vloss=True,
):
    """PPO + VAE objective, as a pure function of ``agent`` so it can be diffed."""
    mb_obs = batch['mb_obs']
    mb_actions = batch['mb_actions']
    mb_logprobs = batch['mb_logprobs']
    mb_advantages = batch['mb_advantages']
    mb_returns = batch['mb_returns']
    mb_values = batch['mb_values']

    _, rng_new = jax.random.split(batch['rng'])
    _, newlogprob, entropy, newvalue, recon_x, logits, _ = agent.get_action_and_value(
        mb_obs, action=mb_actions, rng=rng_new
    )

    ratio, logratio = compute_ratio(newlogprob.astype(f32), mb_logprobs)
    pg_loss = jnp.mean(
        compute_policy_loss(
            mb_advantages,
            mb_advantages.mean(),
            mb_advantages.std(),
            ratio,
            clip_coef,
            norm_adv,
        )
    )

    newvalue = einops.rearrange(newvalue, 'b 1 -> b')
    v_loss = jnp.mean(compute_value_loss(newvalue, mb_returns, mb_values, clip_coef, clip_vloss))
    entropy_loss = entropy.mean()

    kl_loss = compute_kl_loss(logits)
    recon_loss = compute_vae_loss(recon_x, mb_obs)

    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss + recon_coef * recon_loss + kl_coef * kl_loss
    aux = (pg_loss, v_loss, entropy_loss, recon_loss, kl_loss, logratio, ratio, recon_x, mb_obs)
    return loss, aux


def _read_aux(aux):
    """Map the objective's auxiliary tuple onto the shared PPO scalars."""
    pg_loss, v_loss, entropy_loss, _, _, logratio, ratio, _, _ = aux
    return pg_loss, v_loss, entropy_loss, logratio, ratio


def _extra_metrics(aux):
    """Add the VAE reconstruction/KL losses and the side-by-side recon image."""
    recon_loss, kl_loss = aux[3], aux[4]
    recon_x, mb_obs = aux[7], aux[8]
    image = np.concatenate([np.asarray(mb_obs[0]), np.asarray(recon_x[0], dtype=np.float32)], axis=1)
    return {
        'Losses/recon_loss': recon_loss,
        'Losses/kl_loss': kl_loss,
        'Images/recon_x': image,
    }


# --------------------------------------------------------------------------- #
# Shared loop bindings
# --------------------------------------------------------------------------- #
def train_step(graphdef, state, batch, clip_coef, ent_coef, vf_coef, recon_coef, kl_coef, norm_adv, clip_vloss):
    """One PPO + VAE gradient step for this variant's objective."""
    return _train_step(
        graphdef,
        state,
        batch,
        clip_coef,
        ent_coef,
        vf_coef,
        norm_adv,
        clip_vloss,
        loss_fn=loss_fn,
        coefficients=(recon_coef, kl_coef),
    )


def env_step(global_step, envs, episode, next_obs, next_done, mesh, graphdef, state, rng, config, logger=None):
    """Collect one rollout with this variant's model call."""
    return _env_step(
        global_step,
        envs,
        episode,
        next_obs,
        next_done,
        mesh,
        graphdef,
        state,
        rng,
        config,
        logger=logger,
        get_action_and_value=get_action_and_value,
    )


def train(graphdef, state, data, mesh, config, rng, logger: Any | None = None):
    """Run PPO + VAE update epochs over one rollout and return finite metrics."""
    return _train(
        graphdef,
        state,
        data,
        mesh,
        config,
        rng,
        logger=logger,
        loss_fn=loss_fn,
        coefficients=(config.recon_coef, config.kl_coef),
        get_value_fn=get_value,
        read_aux=_read_aux,
        extra_metrics=_extra_metrics,
    )


def get_optimizer(config, agent):
    """Adam with global-norm clipping over ``agent``'s parameters."""
    return _get_optimizer(config, agent)


__all__ = [
    'compute_advantages_and_target_returns',
    'compute_clipfracs',
    'compute_explained_variance',
    'compute_kl_loss',
    'compute_policy_loss',
    'compute_ratio',
    'compute_vae_loss',
    'compute_value_loss',
    'env_step',
    'get_action_and_value',
    'get_greedy_action',
    'get_optimizer',
    'get_value',
    'loss_fn',
    'train',
    'train_step',
]
