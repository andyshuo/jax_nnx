"""Rollout collection shared by every PPO variant.

The three trainer modules used to carry near-identical copies of :func:`env_step`.
The only variant-specific piece is the model call, which is injected as
``get_action_and_value``; the loop, sharding and episode logging are identical.
"""

from typing import Any

import einops
import jax
import jax.numpy as jnp
import numpy as np
from jax import NamedSharding
from jax.sharding import PartitionSpec as P

from shared.logger import NullLogger

u8 = jnp.uint8
sg = jax.lax.stop_gradient


def env_step(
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
    logger: Any | None = None,
    *,
    get_action_and_value,
):
    """Collect ``config.training_config.num_steps`` steps from the vectorised env.

    ``get_action_and_value`` is the variant's jitted model call. Only its first
    four outputs -- action, logprob, entropy and value -- are consumed, so a
    variant whose agent additionally returns latents (VAE and JEPA do) can pass
    its function unchanged.

    The observations are the only sharded tensors: the ``(num_steps, num_envs)``
    scalars stay replicated because GAE merges the step axis into a flat batch.
    """
    logger = logger or NullLogger()

    for step in range(config.training_config.num_steps):
        global_step += config.training_config.num_envs
        episode.obs[step] = next_obs
        episode.dones[step] = next_done

        rng, step_rng = jax.random.split(rng)
        next_obs = jax.device_put(
            jnp.array(next_obs, dtype=u8),
            NamedSharding(mesh, P('batch', None, None, None)),
        )
        action, logprob, _, value, *_ = get_action_and_value(graphdef, state, next_obs, step_rng)
        action, logprob, value = sg(action), sg(logprob), sg(value)

        episode.actions[step] = action
        episode.logprobs[step] = logprob
        episode.values[step] = einops.rearrange(value, 'b 1 -> b')

        next_obs, reward, next_done, info = envs.step(np.asarray(action))
        episode.rewards[step] = reward

        for item in info:
            if 'episode' in item:
                logger.log(
                    {
                        'charts/episodic_return': item['episode']['r'],
                        'charts/episodic_length': item['episode']['l'],
                    },
                    step=global_step,
                )
                break

    return global_step, episode
