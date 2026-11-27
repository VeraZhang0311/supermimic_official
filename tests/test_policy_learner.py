import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
  gae_returns,
)

NUM_ENVS = 2


class _DummyActor(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros(()))

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return obs["actor"] * self.weight


class _DummyRepresentation(nn.Module):
  dt = 1.0


class _TwoStepEnv:
  """Reward 1 per step; the first step terminates with probability 0.5."""

  num_envs = NUM_ENVS
  max_step_reward = float("inf")

  def __init__(self):
    self.dynamics = nn.Linear(1, 1)
    self.representation = _DummyRepresentation()
    self.step_idx = 0

  def sample_initial_states(self) -> TensorDict:
    return TensorDict({}, batch_size=[NUM_ENVS])

  def reset(self, batch: TensorDict) -> TensorDict:
    del batch
    self.step_idx = 0
    return self._obs()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    rewards = 1.0 + actions.squeeze(-1)
    term_prob = torch.full((NUM_ENVS,), 0.5 if self.step_idx == 0 else 0.0)
    self.step_idx += 1
    return self._obs(), rewards, term_prob

  def _obs(self) -> TensorDict:
    obs = {"actor": torch.zeros(NUM_ENVS, 1), "critic": torch.zeros(NUM_ENVS, 1)}
    return TensorDict(obs, batch_size=[NUM_ENVS])


class _ConstantCritic(nn.Module):
  def __init__(self, value: float):
    super().__init__()
    self.value = nn.Parameter(torch.tensor(value))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return obs * 0.0 + self.value


def test_survival_masking_counts_current_transition_reward_before_done():
  learner = BpttPolicyLearner(
    _DummyActor(),
    _TwoStepEnv(),
    BpttPolicyLearnerCfg(horizon=2, gamma=1.0, survival_masking=True),
  )

  stats = learner.update()

  # Return 1 + (1 - 0.5) * 1, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx(1.5 / 2)


def test_actor_critic_bootstraps_the_surviving_last_state():
  learner = ActorCriticPolicyLearner(
    _DummyActor(),
    _ConstantCritic(1.0),
    _TwoStepEnv(),
    ActorCriticPolicyLearnerCfg(horizon=2, gamma=0.99, survival_masking=True),
  )

  stats = learner.update()

  # Return 1 + 0.99 * 0.5 * 1, plus the value 1 discounted by 0.99^2 and by
  # survival 0.5, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx((1.495 + 0.49005) / 2)
  assert torch.isfinite(stats["Policy/value_function"])


class _LinearEnv:
  """Three rollouts with reward ``scale_b * a`` per step: the action gradient of
  rollout b is ``scale_b`` at every step, so ``G_b = |scale_b| sqrt(H)``."""

  num_envs = 3
  max_step_reward = float("inf")

  def __init__(self, scale):
    self.scale = torch.tensor(scale)
    self.dynamics = nn.Linear(1, 1)
    self.representation = _DummyRepresentation()

  def sample_initial_states(self) -> TensorDict:
    return TensorDict({}, batch_size=[3])

  def reset(self, batch: TensorDict) -> TensorDict:
    self._rows = batch.shape[0]
    return self._obs()

  def step(self, actions):
    rewards = self._scale * actions.squeeze(-1)
    return self._obs(), rewards, torch.zeros(self._rows)

  def _obs(self) -> TensorDict:
    obs = {"actor": torch.ones(self._rows, 1), "critic": torch.zeros(self._rows, 1)}
    return TensorDict(obs, batch_size=[self._rows])


def _grad_of_one_update(cap_k: float, chunks: int, horizon: int = 4):
  """Pre-clip policy gradient norm and stats of one update on scales (1, 1, 100).

  The actor's action is its single weight (obs 1), so d(-mean J)/dweight is
  -(1/3) sum_b w_b H scale_b."""
  env = _LinearEnv([1.0, 1.0, 100.0])
  rows = iter([(0, 3)] if chunks == 1 else [(0, 1), (1, 2), (2, 3)])

  def reset(batch, _orig=env.reset):
    lo, hi = next(rows)
    env._scale = env.scale[lo:hi]
    return _orig(batch)

  env.reset = reset
  cfg = BpttPolicyLearnerCfg(
    horizon=horizon, gamma=1.0, lr=0.0, grad_clip_value=0.0,
    grad_accum_chunks=chunks, grad_cap_k=cap_k,
  )  # fmt: skip
  learner = BpttPolicyLearner(_DummyActor(), env, cfg)
  return learner._train_batch(env.sample_initial_states())


@pytest.mark.parametrize("chunks", [1, 3])
def test_rollout_cap_off_and_unbinding_cap_give_the_plain_gradient(chunks):
  plain = _grad_of_one_update(0.0, chunks)
  loose = _grad_of_one_update(1e9, chunks)
  assert plain["grad_norm"].item() == pytest.approx(4 * 102 / 3)
  assert loose["grad_norm"].item() == pytest.approx(plain["grad_norm"].item(), rel=1e-6)
  assert "cap_fraction" not in plain
  assert loose["cap_fraction"].item() == 0.0


@pytest.mark.parametrize("chunks", [1, 3])
def test_rollout_cap_shortens_the_large_rollout_to_k_medians(chunks):
  # Norms sqrt(H) * (1, 1, 100); median sqrt(H) over the whole batch, also when the
  # rollouts are imagined in separate chunks. k = 2 weighs the large one by 2 / 100.
  stats = _grad_of_one_update(2.0, chunks)
  assert stats["grad_norm"].item() == pytest.approx(4 * (1 + 1 + 2) / 3, rel=1e-6)
  assert stats["cap_fraction"].item() == pytest.approx(1 / 3)
  assert stats["cap_norm_removed"].item() == pytest.approx(1 - 4 / 102, rel=1e-6)
  assert stats["rollout_grad_median"].item() == pytest.approx(2.0)  # sqrt(4)
  assert stats["rollout_grad_max_over_median"].item() == pytest.approx(100.0)


def test_gae_returns_discount_by_soft_done():
  returns = gae_returns(
    values=torch.zeros(2, 1),
    last_value=torch.zeros(1),
    rewards=torch.ones(2, 1),
    dones=torch.tensor([[0.5], [0.0]]),
    gamma=0.99,
    lam=1.0,
  )

  assert torch.allclose(returns, torch.tensor([[1.495], [1.0]]))
