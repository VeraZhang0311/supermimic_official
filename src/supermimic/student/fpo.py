"""FPO++ fine-tuning of the DAgger flow-matching student on the env reward.

Starts from a DAgger ``student.pt`` (``init_student``, e.g. iter_027000) in the DAgger
run's env, reward, inputs and reset sampler, and trains it with the FPO++ objective of
``supermimic.learners.fpo`` (per-pair likelihood ratio from the flow-matching loss,
ASPO trust region, loss clamps). One iteration:

  1. ``fpo.num_steps`` env steps of every world. The student acts by
     ``fpo.train_denoise_steps`` Euler steps (50) from ``fpo.train_noise_scale`` x N(0, I)
     init noise (1); evaluation keeps the deterministic recipe (6 steps, zero noise).
     Each executed action gets ``fpo.samples_per_action`` (time, noise) pairs, the
     times logit-normal as in the DAgger loss (``fpo.ratio_times``), and their
     flow-matching losses under the collecting policy (x0, or velocity with
     ``fpo.ratio_loss``). The teacher labels every state (``action_teacher_MSE`` of the
     zero-noise action; a training target only with ``fpo.teacher_weight``).
  2. Advantages by GAE with the critic: the teacher run's ``critic.pt`` (input: rep
     state, world-model goal, sim context) with three zero-initialized input columns
     for the student's mode (one-hot). Time-outs bootstrap their value.
  3. ``fpo.epochs`` x ``fpo.num_minibatches``: a critic step (MSE to the returns) and,
     from iteration ``fpo.critic_warmup`` on, an actor step on the FPO++ surrogate (plus
     the CAPS smoothness term with ``fpo.caps_weight`` and the teacher's flow-matching
     loss with ``fpo.teacher_weight``, both off by default).

The student's input normalizers stay frozen. Every ``eval_interval`` iterations (and
at the start) the protected evaluation runs in all three modes with the monitors of
``run_student(monitor_samples=...)``: the zero-noise action rate, the noise-1 action
spread and the per-step reward, whose gap to the training reward (noisy actions,
training clips) is logged per mode. With ``fpo.probe_rows`` every actor update also
re-samples a probe of the rollout's rows with the same noise before and after it: how far
the deployed and the collecting actions moved (``shift_a0``, ``shift_sample``), next to
what the ratio sees (``dloss_*`` by flow time).
"""

from __future__ import annotations

import json
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import wandb
from tensordict import TensorDict

from supermimic.learners.fpo import (
  FpoCfg,
  fpo_surrogate,
  load_teacher_critic,
  normalize_advantages,
  pair_loss,
  probe_shift,
  uniform_flow_times,
)
from supermimic.learners.ppo import gae
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.student import model as M
from supermimic.student.condition import (
  MODES,
  StudentInputs,
  StudentInputsCfg,
  compact,
  expand,
)
from supermimic.student.dagger import (
  EVAL_CHECKPOINTS,
  PROGRESS,
  STUDENT,
  TRAINER_STATE,
  _save_atomic,
  load_init_student,
  make_env,
  make_return_sampler,
)
from supermimic.student.episodes import EpisodeOutcomes
from supermimic.student.shape import library_shape_points
from supermimic.student.teacher import Teacher, TeacherCfg

FPO_MODE_PROBABILITIES = (0.3, 0.2, 0.5)  # dense / vr3pt / planner, the user's mix (2026-12-07)
ACTION, OLD_LOSS, CFM_NOISE, CFM_T, CRITIC_OBS, VALID = "action", "old_loss", "cfm_noise", "cfm_t", "critic_obs", "valid"
PROBE_PAIRS = 8  # uniform-time pairs per probe row for the dloss_* monitors

# W&B dashboard (project fpo_plus). W&B makes one chart per key and a section per key prefix
# (before the first "/"), in the order the keys first appear: the evaluation sections come
# first (logged at iteration 0), each metric as three charts dense / vr3pt / planner.
# Everything else goes to progress.jsonl only.
EVAL_PANELS = (  # (section, chart, Eval/<mode>/all/<stat>, x scored clips: a count of 84)
  ("eval_pass", "joint", "body_and_object_pose_pass_rate", True),
  ("eval_pass", "joint_position", "body_and_object_position_pass_rate", True),
  ("eval_pass", "phc", "phc_pass_rate", False),
  ("eval_error", "body_m", "body_err_m/mean", False),
  ("eval_error", "object_position_m", "object_pos_err_m/mean", False),
  ("eval_error", "fell", "fell_rate", False),
  ("eval_smooth", "action_rate", "action_rate_l2", False),
  ("eval_smooth", "action_spread", "action_spread", False),
)
"""``eval_smooth/reward_gap_<mode>`` (training minus evaluation reward per step) completes the
evaluation."""
TRAIN_PANELS = (  # (chart, window-mean key)
  ("train/reward", "mean_HOI_reward"),
  ("train/teacher_mse", "action_teacher_MSE"),
  ("train/action_rate", "action_rate_l2"),
  ("train/noise_dev", "noise_dev"),
  ("train/iteration_s", "iteration_s"),
  ("fpo/surrogate", "surrogate"),
  ("fpo/clip_fraction", "clip_fraction"),
  ("fpo/ratio_dev", "ratio_dev"),
  ("fpo/grad_norm", "grad_norm"),
  ("fpo/value_loss", "value_loss"),
  ("fpo/explained_variance", "explained_variance"),
  ("fpo/shift_a0", "shift_a0"),  # how far the deployed action moved in the iteration
  ("fpo/shift_sample", "shift_sample"),
  ("fpo/caps_loss", "caps_loss"),  # only with the CAPS switch
  ("fpo/teacher_loss", "teacher_loss"),  # only with the teacher switch
)
EPISODE_PANELS = (  # (chart, EpisodeOutcomes key with {m} the mode)
  ("success", "mode/{m}/success_rate"),
  ("fall", "fail_{m}/fall"),
  ("object_lost", "fail_{m}/tracking"),
)


def fpo_eval_dashboard(row: dict, reward_gap: dict[str, float]) -> dict[str, float]:
  """The evaluation charts of one ``evaluate()`` row (all three modes)."""
  out: dict[str, float] = {}
  for section, chart, stat, count in EVAL_PANELS:
    for m in MODES:
      g = f"Eval/{m}/all"
      value = row.get(f"{g}/{stat}")
      if value is None:
        continue
      if count:
        value = value * (row.get(f"{g}/clips", np.nan) - row.get(f"{g}/unscored_clips", 0.0))
      out[f"{section}/{chart}_{m}"] = float(value)
  for m in MODES:
    if m in reward_gap:
      out[f"eval_smooth/reward_gap_{m}"] = float(reward_gap[m])
  return out


def fpo_train_dashboard(mean: dict[str, float], outcomes: dict[str, float]) -> dict[str, float]:
  """The training charts: window means of the logged iteration values and the episode outcomes."""
  out = {chart: mean[key] for chart, key in TRAIN_PANELS if key in mean}
  for chart, key in EPISODE_PANELS:
    for m in MODES:
      value = outcomes.get(key.format(m=m))
      if value is not None:
        out[f"episodes/{chart}_{m}"] = float(value)
  return out


def wandb_config(cfg: FpoRunnerCfg) -> dict:
  """The run's settings for the W&B runs table: a flat handful (the full cfg is fpo_cfg.json)."""
  f = cfg.fpo
  return {
    "init_student": cfg.init_student, "teacher": cfg.teacher.checkpoint, "train_library": cfg.train_library,
    "eval_library": cfg.eval_library, "modes": "/".join(f"{p:g}" for p in cfg.inputs.mode_probabilities),
    "num_envs": cfg.num_envs, "num_steps": f.num_steps, "train_sampler": f"{f.train_denoise_steps} steps, noise {f.train_noise_scale:g}",
    "pairs_per_action": f.samples_per_action, "trust_region": f.trust_region, "clip": f.clip,
    "actor_lr": f.actor_lr, "critic_lr": f.critic_lr, "epochs_x_minibatches": f"{f.epochs}x{f.num_minibatches}",
    "ratio_loss": f"{f.ratio_loss}, {f.ratio_times} t", "critic_warmup": f.critic_warmup,
    "caps_weight": f.caps_weight, "teacher_weight": f.teacher_weight,
    "action_perturb_std": f.action_perturb_std,
  }  # fmt: skip


@dataclass
class FpoRunnerCfg:
  train_library: str = ""
  eval_library: str | None = None
  init_student: str = ""
  """The DAgger ``student.pt`` to start from (model cfg and weights, normalizers included)."""
  teacher: TeacherCfg = field(default_factory=TeacherCfg)
  """Labels, and ``critic.pt`` in the same directory starts the critic."""
  inputs: StudentInputsCfg = field(default_factory=lambda: StudentInputsCfg(mode_probabilities=FPO_MODE_PROBABILITIES))
  fpo: FpoCfg = field(default_factory=FpoCfg)

  physics: str = "hw3"
  action_contract: str = "mjlab"
  push: bool = False
  num_envs: int = 4096
  sampling: str = "return"
  """Reset distribution: "return" (the teacher's ReturnSampler on env rewards) or "uniform"."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)

  max_iterations: int = 5000
  seed: int = 42
  log_interval: int = 10
  outcome_window: int = 20
  """Iterations whose ended episodes make up the ``mode/`` and ``fail_<mode>/`` rates."""
  save_interval: int = 50
  eval_interval: int = 100
  eval_start: bool = True
  """Evaluate the starting student at iteration 0 (the monitors' baseline)."""
  monitor_samples: int = 16
  """Noise-1 samples per evaluation step for the action-spread monitor (0: no monitors)."""
  log_dir: str | None = None
  run_name: str | None = None
  wandb_project: str = "fpo_plus"
  wandb_mode: str = "online"


class FpoRunner:
  def __init__(self, cfg: FpoRunnerCfg, device: str = "cuda:0"):
    if not cfg.train_library or not cfg.teacher.checkpoint or not cfg.init_student:
      raise ValueError("train_library, teacher.checkpoint and init_student are required")
    self.cfg, self.device = cfg, device
    f = cfg.fpo
    torch.manual_seed(cfg.seed)
    self.env, env_cfg = make_env(cfg, device)
    self.raw = self.env.unwrapped
    self.cmd = self.raw.command_manager.get_term("motion")
    self.env.reset()

    self.teacher = Teacher(self.env, cfg.teacher, device)
    self.student, payload = load_init_student(cfg.init_student, cfg.inputs, device)
    self.model_cfg = self.student.cfg
    self.shape_points = library_shape_points(cfg.train_library, self.model_cfg.object_points).to(device)
    self.inputs = StudentInputs(self.raw, cfg.inputs, self.model_cfg, self.shape_points, seed=cfg.seed)
    self.candidates = self.inputs.candidates
    self.critic, self.critic_width = load_teacher_critic(
      str(Path(cfg.teacher.checkpoint) / "critic.pt"), len(MODES), device
    )
    self.actor_optimizer = torch.optim.AdamW(
      self.student.parameters(), lr=f.actor_lr, betas=f.betas, weight_decay=f.weight_decay
    )
    self.critic_optimizer = torch.optim.AdamW(
      self.critic.parameters(), lr=f.critic_lr, betas=f.betas, weight_decay=f.weight_decay
    )
    self.sampler: ReturnSampler | None = None
    if cfg.sampling == "return":
      self.sampler = make_return_sampler(cfg.return_sampler, self.env, env_cfg, cfg.num_envs, device)
    self.evaluator = None
    if cfg.eval_library:
      from supermimic.student.evaluate import StudentEvaluator

      self.evaluator = StudentEvaluator(
        self.teacher, cfg.train_library, cfg.eval_library, cfg.inputs, self.shape_points,
        physics=cfg.physics, action_contract=cfg.action_contract, device=device,
      )  # fmt: skip
    self.gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    self.probe_gen = torch.Generator(device=device).manual_seed(cfg.seed + 2)  # keeps gen's stream
    self.iteration, self.actor_updates = 0, 0
    self.outcomes = EpisodeOutcomes(MODES, self.raw.step_dt, cfg.outcome_window, device)
    self.reward_scale = self.raw.step_dt if getattr(self.raw.reward_manager, "_scale_by_dt", True) else 1.0
    self._prev_a0: torch.Tensor | None = None
    self._prev_done = torch.ones(cfg.num_envs, dtype=torch.bool, device=device)
    self._caps_first: torch.Tensor | None = None
    self._mode_reward = torch.zeros(2, len(MODES), dtype=torch.float64, device=device)  # since the last eval
    self._stop = False
    n_params = sum(p.numel() for p in self.student.parameters())
    print(
      f"[INFO] FPO++ from {cfg.init_student} (iteration {payload.get('iteration')}): {n_params / 1e6:.1f} M "
      f"parameters, {cfg.num_envs} worlds x {f.num_steps} steps, critic {self.critic_width}+{len(MODES)} inputs "
      f"from {cfg.teacher.checkpoint}",
      flush=True,
    )

  # ---------------------------------------------------------------- helpers

  def _features(self, td: TensorDict) -> torch.Tensor:
    """The condition feature, the encoder under bf16 autocast (``fpo.bf16``), as fp32."""
    enabled = self.cfg.fpo.bf16 and str(self.device).startswith("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
      feat = self.student.encode_cond(td)
    return feat.float()

  def _pair_times(self, shape: tuple[int, ...]) -> torch.Tensor:
    if self.cfg.fpo.ratio_times == "uniform":
      return uniform_flow_times(shape, self.device, self.gen)
    return self.student.flow_times(shape, self.device, self.gen)

  def _pair_losses(self, feat: torch.Tensor, action: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The ratio's per-pair losses (B, N) of ``action`` (``fpo.ratio_loss``)."""
    return pair_loss(self.student.sample_losses(feat, action, noise, t), t, self.cfg.fpo.ratio_loss)

  def _expand(self, part: TensorDict) -> TensorDict:
    shape = self.shape_points if self.model_cfg.use_shape else None
    return expand(part, self.candidates, self.model_cfg.num_bodies, shape)

  def _critic_input(self, critic_obs: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
    if critic_obs.shape[-1] != self.critic_width:
      raise ValueError(f"critic input has {critic_obs.shape[-1]} columns, critic.pt expects {self.critic_width}")
    return torch.cat([critic_obs, torch.nn.functional.one_hot(mode, len(MODES)).float()], dim=-1)

  # --------------------------------------------------------------- collection

  @torch.no_grad()
  def collect(self) -> tuple[TensorDict, dict[str, float]]:
    cfg, f, env, raw = self.cfg, self.cfg.fpo, self.env, self.raw
    n, dev, d, k = cfg.num_envs, self.device, self.model_cfg.action_dim, f.samples_per_action
    obs = env.get_observations()
    rows, values, rewards_boot, dones = [], [], [], []
    z = lambda: torch.zeros(len(MODES), dtype=torch.float64, device=dev)  # noqa: E731
    acc = {"teacher_err": z(), "noise_dev": z(), "rate": z(), "rate_n": z(), "reward": z(), "count": z()}
    nonfinite = 0
    self.student.eval()
    for _ in range(f.num_steps):
      td = self.inputs.observe()
      mode = td[M.MODE]
      label, critic_obs = self.teacher.act_and_critic_obs(obs)
      critic_in = self._critic_input(critic_obs, mode)
      value = self.critic(critic_in).squeeze(-1)
      feat = self._features(td)
      start = torch.randn(n, d, generator=self.gen, device=dev) * f.train_noise_scale
      action = self.student.sample(feat, start, f.train_denoise_steps)
      if f.action_perturb_std > 0:
        action = action + f.action_perturb_std * torch.randn(n, d, generator=self.gen, device=dev)
      a0 = self.student.sample(feat, torch.zeros(n, d, device=dev))
      valid = torch.isfinite(action).all(-1)
      nonfinite += int((~valid).sum())
      action = torch.where(valid[:, None], action, label)
      noise = torch.randn(n, k, d, generator=self.gen, device=dev)
      t = self._pair_times((n, k, 1))
      old_loss = self._pair_losses(feat, action, noise, t)

      acc["teacher_err"].index_add_(0, mode, (a0 - label).square().mean(-1).double())
      acc["noise_dev"].index_add_(0, mode, (action - a0).square().mean(-1).double())
      acc["count"].index_add_(0, mode, torch.ones(n, dtype=torch.float64, device=dev))
      if self._prev_a0 is not None:
        pair = ~self._prev_done
        acc["rate"].index_add_(0, mode[pair], (a0 - self._prev_a0)[pair].square().sum(-1).double())
        acc["rate_n"].index_add_(0, mode[pair], torch.ones(int(pair.sum()), dtype=torch.float64, device=dev))

      row = compact(td, self.candidates, self.cmd.world_variant)
      row[M.EXPERT_ACTION] = label
      row[ACTION], row[OLD_LOSS], row[CFM_NOISE], row[CFM_T] = action, old_loss, noise, t
      row[CRITIC_OBS], row[VALID] = critic_in, valid
      rows.append(row)

      frames = self.cmd.time_steps.clone()
      length = raw.episode_length_buf.clone()
      obs, rewards, step_dones, _ = env.step(action)
      tm = raw.termination_manager
      done = step_dones.bool()
      time_outs = tm.time_outs.bool()
      acc["reward"].index_add_(0, mode, rewards.double() / self.reward_scale)
      terms = {name: tm.get_term(name) for name in tm.active_terms}
      self.outcomes.observe(mode, length + 1, done, tm.terminated, terms)
      if self.sampler is not None:
        clip_end = tm.get_term("motion_end").bool()
        weights = self.sampler.record(frames, rewards, done & ~time_outs, clip_end, time_outs & ~clip_end)
        if weights is not None:
          self.cmd.set_sampling_distribution(weights)
      values.append(value)
      rewards_boot.append(rewards + f.gamma * value * time_outs.float())  # a time-out is not the task's end
      dones.append(done)
      self._prev_a0, self._prev_done = a0, done
    self.outcomes.end_iteration()

    _, last_obs = self.teacher.act_and_critic_obs(obs)
    last_value = self.critic(self._critic_input(last_obs, self.inputs.mode)).squeeze(-1)
    values_t, dones_t = torch.stack(values), torch.stack(dones)
    advantages, returns = gae(values_t, last_value, torch.stack(rewards_boot), dones_t, f.gamma, f.lam)
    rollout = torch.cat(rows, dim=0)  # time-major: index t * n + world
    rollout["values"], rollout["advantages"], rollout["returns"] = (
      values_t.reshape(-1), advantages.reshape(-1), returns.reshape(-1)
    )
    # CAPS pairs: (t, t + 1) of one episode, by the index of the first.
    self._caps_first = torch.nonzero(~dones_t[:-1].flatten()).flatten()

    self._mode_reward[0] += acc["reward"]
    self._mode_reward[1] += acc["count"]
    count = acc["count"].clamp(min=1)
    out = {
      "mean_HOI_reward": float(acc["reward"].sum() / count.sum()),
      "action_teacher_MSE": float(acc["teacher_err"].sum() / count.sum()),
      "noise_dev": float((acc["noise_dev"].sum() / count.sum()).sqrt()),
      "action_rate_l2": float(acc["rate"].sum() / acc["rate_n"].sum().clamp(min=1)),
      "return_mean": float(returns.mean()),
      "value_mean": float(values_t.mean()),
      "nonfinite_actions": float(nonfinite),
    }
    for i, name in enumerate(MODES):
      out[f"reward/{name}"] = float(acc["reward"][i] / count[i])
      out[f"action_mse/{name}"] = float(acc["teacher_err"][i] / count[i])
      out[f"action_rate_l2/{name}"] = float(acc["rate"][i] / acc["rate_n"][i].clamp(min=1))
    return rollout, out

  # ------------------------------------------------------------------- update

  def update(self, rollout: TensorDict) -> dict[str, float]:
    f = self.cfg.fpo
    total = len(rollout)
    adv = normalize_advantages(rollout["advantages"], f.advantage_clamp)
    if f.shuffle_advantages:  # diagnostic: no signal
      adv = adv[torch.randperm(len(adv), generator=self.gen, device=adv.device)]
    if f.negate_advantages:  # diagnostic: the signal downhill
      adv = -adv
    returns = rollout["returns"]
    train_actor = self.iteration >= f.critic_warmup
    probe = self._probe_draw(len(rollout)) if train_actor and f.probe_rows > 0 else None
    before = None if probe is None else self._probe_state(rollout, probe)
    size = total // f.num_minibatches
    k = f.samples_per_action
    sums: dict[str, float] = {}

    def add(key: str, value: float, weight: float = 1.0) -> None:
      v, w = sums.get(key, (0.0, 0.0))
      sums[key] = (v + value * weight, w + weight)

    self.student.train()
    first = True
    for _ in range(f.epochs):
      perm = torch.randperm(total, generator=self.gen, device=self.device)
      for m in range(f.num_minibatches):
        idx = perm[m * size : (m + 1) * size]
        value = self.critic(rollout[CRITIC_OBS][idx]).squeeze(-1)
        value_loss = (value - returns[idx]).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), f.max_grad_norm)
        self.critic_optimizer.step()
        add("value_loss", float(value_loss.detach()))
        if not train_actor:
          continue

        self.actor_optimizer.zero_grad(set_to_none=True)
        for chunk in idx.split(f.chunk_size):
          part = rollout[chunk]
          td = self._expand(part)
          new_loss = self._pair_losses(self._features(td), part[ACTION], part[CFM_NOISE], part[CFM_T])
          per_pair, stats = fpo_surrogate(part[OLD_LOSS], new_loss, adv[chunk], f)
          weight = part[VALID].float()[:, None]
          surrogate = (per_pair * weight).sum() / (len(idx) * k)
          loss = surrogate
          share = len(chunk) / len(idx)
          if f.teacher_weight > 0:
            enabled = f.bf16 and str(self.device).startswith("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
              teacher_loss, _ = self.student.loss(td, part[M.EXPERT_ACTION].float())
            loss = loss + f.teacher_weight * teacher_loss * share
            add("teacher_loss", float(teacher_loss.detach()), share)
          loss.backward()
          add("surrogate", float(surrogate.detach()) / share, share)
          for key, v in stats.items():
            add(key, float(v), share)
          if first:  # before any actor step of this iteration: should read ~0 (numerics only)
            sums["ratio_dev_first"] = (float(stats["ratio_dev"]), 1.0)
            first = False
        if f.caps_weight > 0 and self._caps_first is not None and len(self._caps_first):
          add("caps_loss", self._caps_backward(rollout))
        norm = torch.nn.utils.clip_grad_norm_(self.student.parameters(), f.max_grad_norm)
        if not torch.isfinite(norm):
          self.actor_optimizer.zero_grad(set_to_none=True)
          add("nonfinite_grad", 1.0)
          continue
        self.actor_optimizer.step()
        self.actor_updates += 1
        add("grad_norm", float(norm))

    with torch.no_grad():
      residual = returns - self.critic(rollout[CRITIC_OBS]).squeeze(-1)
      explained = 1.0 - residual.var() / (returns.var() + 1e-8)
    out = {key: v / max(w, 1e-12) for key, (v, w) in sums.items()}
    if probe is not None:
      out |= probe_shift(before, self._probe_state(rollout, probe), probe["t"])
    out |= {
      "explained_variance": float(explained),
      "advantage_std": float(rollout["advantages"].std()),
      "actor_frozen": float(not train_actor),
    }
    return out

  def _probe_draw(self, total: int) -> dict[str, torch.Tensor]:
    """``fpo.probe_rows`` random rollout rows with their sampler start noise and uniform-time
    pairs (``probe_gen``, so the training stream is untouched)."""
    f, g, dev, d = self.cfg.fpo, self.probe_gen, self.device, self.model_cfg.action_dim
    rows = torch.randperm(total, generator=g, device=dev)[: f.probe_rows]
    p = len(rows)
    return {
      "rows": rows,
      "start": torch.randn(p, d, generator=g, device=dev) * f.train_noise_scale,
      "noise": torch.randn(p, PROBE_PAIRS, d, generator=g, device=dev),
      "t": uniform_flow_times((p, PROBE_PAIRS, 1), dev, g),
    }

  @torch.no_grad()
  def _probe_state(self, rollout: TensorDict, probe: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The probe rows' deployed (zero-noise) and collecting-sampler actions and the x0 losses
    of their stored actions at the probe's pairs, under the current student."""
    part = rollout[probe["rows"]]
    feat = self._features(self._expand(part))
    return {
      "a0": self.student.sample(feat, torch.zeros_like(probe["start"])),
      "sample": self.student.sample(feat, probe["start"], self.cfg.fpo.train_denoise_steps),
      "x0_loss": self.student.sample_losses(feat, part[ACTION], probe["noise"], probe["t"]),
    }

  def _caps_backward(self, rollout: TensorDict) -> float:
    """Back-propagate the CAPS term on ``caps_pairs`` random step pairs of one episode;
    returns its value (before the weight)."""
    f, n = self.cfg.fpo, self.cfg.num_envs
    first = self._caps_first
    pick = first[torch.randint(len(first), (f.caps_pairs,), generator=self.gen, device=self.device)]
    total = 0.0
    for chunk in pick.split(max(1, f.chunk_size // 2)):
      a = self._zero_noise_action(rollout[chunk])
      b = self._zero_noise_action(rollout[chunk + n])
      caps = (a - b).square().mean(-1).mean()
      (f.caps_weight * caps * len(chunk) / len(pick)).backward()
      total += float(caps.detach()) * len(chunk) / len(pick)
    return total

  def _zero_noise_action(self, part: TensorDict) -> torch.Tensor:
    """The deployed action (zero noise, the model's steps), differentiable."""
    feat = self._features(self._expand(part))
    return self.student.sample(feat, torch.zeros(len(part), self.model_cfg.action_dim, device=self.device))

  # ------------------------------------------------------------- checkpoints

  def _student_payload(self) -> dict:
    return {
      "model": self.student.state_dict(),
      "model_cfg": asdict(self.model_cfg),
      "inputs_cfg": asdict(self.cfg.inputs),
      "iteration": self.iteration,
      "updates": self.actor_updates,
      "teacher": self.cfg.teacher.checkpoint,
      "init_student": self.cfg.init_student,
      "fpo": asdict(self.cfg.fpo),
    }

  def _trainer_state(self) -> dict:
    return {
      "student": self._student_payload(),
      "critic": self.critic.state_dict(),
      "actor_optimizer": self.actor_optimizer.state_dict(),
      "critic_optimizer": self.critic_optimizer.state_dict(),
      "sampler": None if self.sampler is None else self.sampler.state_dict(),
      "outcomes": self.outcomes.state_dict(),
      "iteration": self.iteration,
      "actor_updates": self.actor_updates,
      "wandb_run_id": wandb.run.id if wandb.run is not None else None,
      "cfg": asdict(self.cfg),
    }

  def _restore(self, state: dict) -> None:
    self.student.load_state_dict(state["student"]["model"])
    self.critic.load_state_dict(state["critic"])
    self.actor_optimizer.load_state_dict(state["actor_optimizer"])
    self.critic_optimizer.load_state_dict(state["critic_optimizer"])
    if self.sampler is not None and state["sampler"] is not None:
      self.sampler.load_state_dict(state["sampler"])
      self.cmd.set_sampling_distribution(self.sampler._distribution())
    self.outcomes.load_state_dict(state["outcomes"])
    self.iteration, self.actor_updates = state["iteration"], state["actor_updates"]

  def _request_stop(self, signum, frame) -> None:
    del signum, frame
    self._stop = True

  # --------------------------------------------------------------------- eval

  def evaluate(self) -> dict:
    from supermimic.student.evaluate import summary

    row = {}
    for mode, name in enumerate(MODES):
      t0 = time.time()
      result = self.evaluator.run_student(self.student, mode, monitor_samples=self.cfg.monitor_samples)
      row.update(result)
      g = f"Eval/{name}/all"
      monitors = (
        f", action rate {result[f'{g}/action_rate_l2']:.4f}, spread {result[f'{g}/action_spread']:.3f}, "
        f"reward {result[f'{g}/mean_reward']:.3f}"
        if f"{g}/action_rate_l2" in result
        else ""
      )
      print(f"[EVAL] iteration {self.iteration} {summary(result, name)}{monitors} ({time.time() - t0:.0f} s)", flush=True)
    return row

  def _eval_and_record(self, log_dir: Path, record, save_student: bool) -> None:
    row = self.evaluate()
    train_reward = (self._mode_reward[0] / self._mode_reward[1].clamp(min=1)).tolist()
    gap = {}
    for i, name in enumerate(MODES):
      key = f"Eval/{name}/all/mean_reward"
      if key in row and self._mode_reward[1, i] > 0:
        gap[name] = train_reward[i] - row[key]
    self._mode_reward.zero_()
    dash = fpo_eval_dashboard(row, gap)
    wandb.log(dash, step=self.iteration)
    record({"kind": "eval", "train/iteration": self.iteration, **dash})
    eval_dir = log_dir / EVAL_CHECKPOINTS / f"iter_{self.iteration:06d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if save_student:
      torch.save(self._student_payload(), eval_dir / STUDENT)
    tables = {k: v for k, v in row.items() if k.endswith("clips_table")}
    (eval_dir / "eval_clips.json").write_text(
      json.dumps({k: {"columns": t.columns, "data": t.data} for k, t in tables.items()}, default=str)
    )
    full = {k: v for k, v in row.items() if not k.endswith("clips_table")}
    (eval_dir / "eval_metrics.json").write_text(json.dumps(full, default=float))

  # ---------------------------------------------------------------------- run

  def run(self) -> None:
    cfg, f = self.cfg, self.cfg.fpo
    log_dir = Path(cfg.log_dir or Path("logs", "SuperMimic-HOI-G1-student-fpo", time.strftime("%Y-%m-%d_%H-%M-%S")))
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = log_dir / TRAINER_STATE
    state = torch.load(state_path, map_location=self.device, weights_only=False) if state_path.exists() else None
    if state is not None:
      print(f"[INFO] resuming {log_dir} at iteration {state['iteration']}", flush=True)
      self._restore(state)
    (log_dir / "fpo_cfg.json").write_text(json.dumps(asdict(cfg), indent=1))
    wandb.init(
      project=cfg.wandb_project, name=cfg.run_name, dir=str(log_dir),
      id=None if state is None else state["wandb_run_id"], resume="allow", mode=cfg.wandb_mode,
      config=wandb_config(cfg),
    )  # fmt: skip
    previous = signal.signal(signal.SIGTERM, self._request_stop)
    progress = log_dir / PROGRESS

    def record(row: dict) -> None:
      with progress.open("a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")

    if state is None and self.evaluator is not None and cfg.eval_start:
      self._eval_and_record(log_dir, record, save_student=False)
    del state

    window: dict[str, list[float]] = {}
    t_log = time.time()
    while self.iteration < cfg.max_iterations:
      t0 = time.time()
      rollout, collect_logs = self.collect()
      t1 = time.time()
      update_logs = self.update(rollout)
      del rollout
      t2 = time.time()
      self.iteration += 1
      for key, v in {**collect_logs, **update_logs, "time/collect_s": t1 - t0, "time/update_s": t2 - t1}.items():
        window.setdefault(key, []).append(v)

      if self.iteration % cfg.log_interval == 0:
        mean = {key: float(np.mean(v)) for key, v in window.items()}
        samples_per_s = cfg.num_envs * f.num_steps * cfg.log_interval / (time.time() - t_log)
        mean["iteration_s"] = mean["time/collect_s"] + mean["time/update_s"]
        outcomes = self.outcomes.metrics()
        dash = fpo_train_dashboard(mean, outcomes)
        detail = {f"Train/{key}": v for key, v in mean.items()} | outcomes
        detail["Train/iteration"], detail["Train/actor_updates"] = self.iteration, self.actor_updates
        detail["Train/samples_per_s"] = samples_per_s
        detail.update(self.cmd.log_stats() if hasattr(self.cmd, "log_stats") else {})
        wandb.log(dash, step=self.iteration)
        record({"kind": "train", **dash, **detail})
        success = "/".join(f"{outcomes.get(f'mode/{m}/success_rate', float('nan')):.2f}" for m in MODES)
        print(
          f"[TRAIN] it {self.iteration} upd {self.actor_updates} reward {mean['mean_HOI_reward']:.3f} "
          f"value_loss {mean['value_loss']:.4f} ev {mean['explained_variance']:.2f} "
          f"surrogate {mean.get('surrogate', float('nan')):.4f} clip {mean.get('clip_fraction', float('nan')):.3f} "
          f"ratio_dev {mean.get('ratio_dev', float('nan')):.4f} (first {mean.get('ratio_dev_first', float('nan')):.5f}) "
          f"cfm {mean.get('cfm_loss', float('nan')):.4f} shift a0/sample {mean.get('shift_a0', float('nan')):.2e}/"
          f"{mean.get('shift_sample', float('nan')):.2e} act_mse {mean['action_teacher_MSE']:.3f} "
          f"rate {mean['action_rate_l2']:.4f} success d/v/p {success} "
          f"collect {mean['time/collect_s']:.1f} s update {mean['time/update_s']:.1f} s {samples_per_s:.0f} samples/s",
          flush=True,
        )
        window.clear()
        t_log = time.time()

      if self.evaluator is not None and self.iteration % cfg.eval_interval == 0:
        self._eval_and_record(log_dir, record, save_student=True)
      if self.iteration % cfg.save_interval == 0 or self._stop or self.iteration == cfg.max_iterations:
        _save_atomic(self._student_payload(), log_dir / STUDENT)
        _save_atomic(self._trainer_state(), state_path)
      if self._stop:
        print(f"[INFO] SIGTERM: saved {state_path} after iteration {self.iteration}", flush=True)
        wandb.mark_preempting()
        break
    signal.signal(signal.SIGTERM, previous)
    wandb.finish()
