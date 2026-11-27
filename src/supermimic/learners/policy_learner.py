"""Policy learners using a differentiable world model."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)


@dataclass
class BpttPolicyLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 1
  batch_size: int = 4096
  horizon: int = 32
  gamma: float = 1.0
  survival_masking: bool = True
  beta2: float = 0.95  # faster Adam EMA recovery after gradient spikes
  grad_clip_value: float = 0.1  # per-parameter gradient element clipping
  grad_accum_chunks: int = 0
  """Imagine the batch in this many chunks and step once on the summed gradient
  (same update, less memory). 0 = auto: 4 for HOI, 1 otherwise."""
  ema_decay: float = -1.0
  """Decay of an EMA copy of the actor used for evaluation and export, per policy
  update; training never reads it. 0 disables; -1 = auto: 0.999 for HOI, 0 otherwise."""
  grad_cap_k: float = 0.0
  """Cap each imagined rollout's action-gradient norm at this many times the batch
  median (the per-rollout cap of Dang & Edelkamp 2026, "Trust what repeats"). 0 = off:
  the plain batch-mean gradient, computed as before."""


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
  gamma: float = 0.99
  lam: float = 0.95


def gae_returns(
  values: torch.Tensor,
  last_value: torch.Tensor,
  rewards: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
) -> torch.Tensor:
  """GAE returns ``A_t + V(s_t)`` of a time-major rollout. A soft done ``p_t``
  discounts the next state by ``(1 - p_t) * gamma``."""
  returns = torch.empty_like(values)
  advantage = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class BpttPolicyLearner:
  """Policy Learner using direct Backpropagation Through Time (BPTT)."""

  def __init__(
    self,
    policy: nn.Module,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    device: str = "cpu",
  ):
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.actor_params = list(self.actor.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)
    self.ema_actor: nn.Module | None = None
    if cfg.ema_decay > 0:
      self.ema_actor = copy.deepcopy(policy).eval().requires_grad_(False)

  def update(self) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    starts = [self.wm_env.sample_initial_states() for _ in range(self.cfg.num_batches)]
    logs = self._captured_update(torch.stack(starts))
    self._update_ema()
    return logs

  @torch.no_grad()
  def _update_ema(self) -> None:
    if self.ema_actor is None:
      return
    ema_params = list(self.ema_actor.parameters())
    torch._foreach_lerp_(ema_params, list(self.actor.parameters()), 1.0 - self.cfg.ema_decay)
    for ema_buf, buf in zip(self.ema_actor.buffers(), self.actor.buffers(), strict=True):
      ema_buf.copy_(buf)

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = self.cfg.num_batches
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _imagine(
    self, start: TensorDict, offsets: bool = False
  ) -> tuple[
    torch.Tensor,
    torch.Tensor,
    list[TensorDict],
    TensorDict,
    tuple[list[torch.Tensor], list[TensorDict]],
  ]:
    """One imagined rollout from ``start``: its return (with gradient), the
    actor's auxiliary loss, the detached steps for the critic and the last obs.
    With ``offsets`` a zero tensor is added to every action, so that its gradient
    is the action gradient ``dJ/da_t``, and the actor's detached inputs are kept;
    both are returned last as ``(offsets, actor inputs)``, else empty."""
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    rollout: list[TensorDict] = []
    zs: list[torch.Tensor] = []
    actor_inputs: list[TensorDict] = []
    for t in range(cfg.horizon):
      actions = self._rollout_actor(obs)
      if offsets:
        actor_inputs.append(obs.detach())
        z = torch.zeros_like(actions, requires_grad=True)
        zs.append(z)
        actions = actions + z
      next_obs, reward, term_prob = self.wm_env.step(actions)
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      obs = next_obs
    ret = ret + self._bootstrap(obs, survival, term_prob)
    return ret, aux_loss, rollout, obs, (zs, actor_inputs)

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    """Imagine rollouts from ``start`` (in chunks) and take one actor step on
    the batch-mean return, each rollout's gradient capped if ``grad_cap_k``."""
    cfg = self.cfg
    total = start.shape[0]
    chunks = max(1, cfg.grad_accum_chunks)
    size = -(-total // chunks)
    for optimizer in self.actor_optimizers:
      optimizer.zero_grad(set_to_none=True)
    capped = cfg.grad_cap_k > 0
    returns, rollouts, last_obs, kept = [], [], [], []
    for lo in range(0, total, size):
      ret, aux_loss, rollout, obs, (zs, inputs) = self._imagine(
        start[lo : lo + size], offsets=capped
      )
      loss = -ret + aux_loss
      if capped:
        # First pass: the action gradients only; the policy's step waits for the
        # batch median.
        grads = torch.autograd.grad(loss.sum(), zs)
        kept.append((inputs, torch.stack(grads, dim=1)))
      else:
        (loss.sum() / total).backward()
      returns.append(ret.detach())
      rollouts.append(rollout)
      last_obs.append(obs.detach())
    cap_stats = self._capped_backward(kept, total) if capped else {}
    grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_params, max_norm=1.0)
    if cfg.grad_clip_value > 0:
      torch.nn.utils.clip_grad_value_(self.actor_params, cfg.grad_clip_value)
    for optimizer in self.actor_optimizers:
      optimizer.step()
    if len(rollouts) > 1:
      rollout = [torch.cat([r[t] for r in rollouts]) for t in range(cfg.horizon)]
      obs = torch.cat(last_obs)
    else:
      rollout, obs = rollouts[0], last_obs[0]
    return {
      "return": torch.cat(returns).mean(),
      "grad_norm": grad_norm,
      **cap_stats,
      **self._fit_critic(rollout, obs),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
    }

  def _capped_backward(
    self, kept: list[tuple[list[TensorDict], torch.Tensor]], total: int
  ) -> dict[str, torch.Tensor]:
    """Second pass of the per-rollout cap. Rollout ``b``'s action gradients
    ``(H, A)`` have norm ``G_b``; it gets the weight ``w_b = min(1, k med(G) / G_b)``
    over the whole batch, and ``sum_t w_b g_bt . pi(o_bt)`` is pulled back through
    the policy at the inputs it saw. That is ``sum_b w_b grad J_b``: the action
    gradient already holds every later effect of an action. The actor's auxiliary
    loss keeps its direct gradient, weighted the same way."""
    norms = torch.cat([g.flatten(1).norm(dim=1) for _, g in kept])
    median = norms.median()
    weights = (self.cfg.grad_cap_k * median / norms.clamp_min(1e-12)).clamp(max=1.0)
    lo = 0
    for inputs, grads in kept:
      w = weights[lo : lo + grads.shape[0]]
      lo += grads.shape[0]
      loss = 0.0
      for t, obs in enumerate(inputs):
        actions = self._rollout_actor(obs)
        aux = getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
        loss = loss + (w * ((grads[:, t] * actions).sum(-1) + aux)).sum()
      (loss / total).backward()
    return {
      "cap_fraction": (weights < 1).float().mean(),
      "cap_norm_removed": 1 - (weights * norms).sum() / norms.sum(),
      "rollout_grad_median": median,
      "rollout_grad_max_over_median": norms.max() / median,
    }

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor | float:
    """Value of the rollout's last state, discounted into its return."""
    del obs, survival, term_prob
    return 0.0

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    """Fit a critic to the rollout after the actor step."""
    del rollout, last_obs
    return {}

  def _graph_state(self) -> list[torch.Tensor]:
    """What the captured update reads that Python can rebind."""
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation]
    return graph_state(modules, self.actor_optimizers)


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """Actor-critic variant that adds a critic bootstrap and GAE critic update."""

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
  ):
    super().__init__(policy, wm_env, cfg, device)
    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], self.cfg.lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor:
    self.critic.requires_grad_(False)
    value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_value = self.critic(last_obs["critic"])
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      self.cfg.gamma,
      self.cfg.lam,
    ).clamp(max=self._v_max)
    obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
    perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in perm.view(4, -1):
        loss = (returns[idx] - self.critic(obs[idx])).pow(2).mean()
        _optimize_step(
          self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return {"value_function": torch.stack(losses).mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
