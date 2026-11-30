"""Behavioural goldens for the three trainer variants.

The move to ``shared/rollout.py`` and ``shared/update.py`` must not change a
single metric.  These goldens were recorded on the unmodified trainers; refresh
them deliberately with ``UPDATE_TRAIN_GOLDENS=1`` if the objective itself is
meant to change.
"""

import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

pytestmark = pytest.mark.slow

GOLDEN_DIR = Path(__file__).resolve().parent / 'goldens'
UPDATE_GOLDENS = os.environ.get('UPDATE_TRAIN_GOLDENS') == '1'
VARIANTS = ('cleanrl', 'vae', 'jepa')
OBS_SHAPE = (16, 16, 3)
ACTION_DIM = 6


@pytest.fixture
def jepa_config():
    """Tiny 16x16 config, mirroring ``test_jepa_train.jepa_config``."""
    from ppo_jepa.config import Config

    config = Config()
    resnet = config.agent_config.resnet_config
    resnet.obs_shape = OBS_SHAPE
    resnet.hidden_dims = [4, 8]

    config.agent_config.proj_config.out_features = 16
    config.agent_config.actor_config.in_features = 16
    config.agent_config.actor_config.out_features = ACTION_DIM
    config.agent_config.critic_config.in_features = 16

    tc = config.training_config
    tc.num_envs = 2
    tc.num_steps = 8
    tc.num_minibatches = 1
    tc.batch_size = tc.num_envs * tc.num_steps
    tc.minibatch_size = tc.batch_size
    tc.update_epochs = 1
    return config


def build_agent(kind, config, rngs):
    """Build the agent and optimizer exactly as ``test_train_smoke`` does."""
    agent_module = __import__(f'ppo_{kind}.agent', fromlist=['PPOAgent'])
    utils = __import__(f'ppo_{kind}.utils', fromlist=['*'])

    if kind == 'jepa':
        agent = agent_module.PPOAgent(config.agent_config, rngs, shift_px=config.shift_px)
    else:
        agent = agent_module.PPOAgent(config.agent_config, rngs)

    optimizer = utils.get_optimizer(config, agent)
    graphdef, state = nnx.split((agent, optimizer))
    return graphdef, state, utils


def build_rollout(config, seed=0):
    """The same synthetic rollout the smoke tests use."""
    tc = config.training_config
    num_steps, num_envs = tc.num_steps, tc.num_envs
    rng = jax.random.PRNGKey(seed)

    obs = jax.random.randint(rng, (num_steps, num_envs) + OBS_SHAPE, 0, 256, dtype=jnp.uint8)
    actions = jax.random.randint(rng, (num_steps, num_envs), 0, ACTION_DIM, dtype=jnp.int32)

    return {
        'obs': obs,
        'actions': actions.astype(jnp.float32),
        'logprobs': -jnp.ones((num_steps, num_envs)),
        'values': jax.random.normal(rng, (num_steps, num_envs)),
        'rewards': jax.random.normal(rng, (num_steps, num_envs)),
        'dones': jnp.zeros((num_steps, num_envs)),
        'next_obs': jax.random.randint(rng, (num_envs,) + OBS_SHAPE, 0, 256, dtype=jnp.uint8),
        'next_done': jnp.zeros((num_envs,)),
    }


def run_tiny_update(kind, config, rngs, mesh):
    graphdef, state, utils = build_agent(kind, config, rngs)
    np.random.seed(0)  # the update loop shuffles minibatches with NumPy
    loss, _, metrics = utils.train(graphdef, state, build_rollout(config), mesh, config, jax.random.PRNGKey(0))
    return loss, metrics


def to_json(value):
    """Convert a scalar JAX/NumPy value or an array to JSON-friendly data."""
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)
    return array.tolist()


@pytest.mark.parametrize('kind', VARIANTS)
def test_train_matches_recorded_golden(kind, request, rngs_factory, single_device_mesh):
    config = request.getfixturevalue(f'{kind}_config')
    mesh, _ = single_device_mesh
    loss, metrics = run_tiny_update(kind, config, rngs_factory(0), mesh)

    payload = {
        'variant': kind,
        'seed': 0,
        'loss': to_json(loss),
        'metrics': {key: to_json(value) for key, value in metrics.items()},
    }
    path = GOLDEN_DIR / f'train_{kind}.json'

    if UPDATE_GOLDENS:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        return

    golden = json.loads(path.read_text(encoding='utf-8'))
    assert payload['variant'] == golden['variant']
    np.testing.assert_allclose(payload['loss'], golden['loss'], rtol=0, atol=1e-6, err_msg=f'{kind} loss')
    assert set(payload['metrics']) == set(golden['metrics']), (
        f'{kind} metric keys changed: '
        f'added={set(payload["metrics"]) - set(golden["metrics"])}, '
        f'missing={set(golden["metrics"]) - set(payload["metrics"])}'
    )
    for key, actual in payload['metrics'].items():
        np.testing.assert_allclose(actual, golden['metrics'][key], rtol=0, atol=1e-6, err_msg=f'{kind} {key}')
