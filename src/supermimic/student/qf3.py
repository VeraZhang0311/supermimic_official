"""QF3 fine-tuning of the DAgger flow-matching student, the teacher's world model as the critic.

Starts from a DAgger ``student.pt`` (``init_student``, e.g. iter_027000) in the DAgger run's
env, reward, inputs and reset sampler. The actor loss is QF3's (``supermimic.learners.qf3``)
with ``Q_WM`` of the teacher checkpoint's world model, actor and critic in place of a
TD-learned Q (``supermimic.student.wm_q``); nothing but the student is trained. One iteration:

  1. ``qf3.num_steps`` env steps of every world. The student acts from
     ``qf3.collect_noise_scale`` x N(0, I) flow init noise; evaluation keeps the deployed
     recipe (zero noise, the model's steps). Each row keeps the student's condition, the
     executed action, the teacher's label and the world model's start state (read before
     the action, as the teacher runner's replay).
  2. ``qf3.updates_per_iteration`` actor steps on batches of ``qf3.batch_size`` rows, half from
     the rollout and half from the replay ring (mode-stratified, ``DaggerReplay``). Per row:
     noise and a logit-normal flow time, the noisy target, the head's x0, QF3's clipped
     one-step prediction ``a_hat``, ``dQ_WM/da`` at ``a_hat`` (``transform_q_grad``), and the
     loss ``q_weight (-g . a_hat) + fm_weight L_fm``.
  3. The rollout joins the ring.

The student's input normalizers stay frozen, and the flow-matching term has no condition
dropout (as FPO's). The replay ring is not saved: a resumed run refills it. Every
``eval_interval`` iterations (and at the start) the protected evaluation runs in all three
modes, with the dashboard of the FPO++ runs.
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

from supermimic.learners.qf3 import (
  Qf3Cfg,
  clipped_prediction,
  fm_loss,
  grad_stats,
  q_surrogate,
  transform_q_grad,
)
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
from supermimic.student.fpo import (
  EPISODE_PANELS,
  FPO_MODE_PROBABILITIES,
  fpo_eval_dashboard,
)
from supermimic.student.replay import DaggerReplay
from supermimic.student.shape import library_shape_points
from supermimic.student.teacher import Teacher, TeacherCfg
from supermimic.student.wm_q import WorldModelQ, WorldModelQCfg

ACTION, VALID, WM_PREFIX = "action", "valid", "wm_"

TRAIN_PANELS = (  # (chart, window-mean key); the evaluation charts are FPO++'s
  ("train/reward", "mean_HOI_reward"),
  ("train/teacher_mse", "action_teacher_MSE"),
  ("train/action_rate", "action_rate_l2"),
  ("train/iteration_s", "iteration_s"),
  ("qf3/q", "q_mean"),
  ("qf3/q_grad_median", "q_grad_median"),
  ("qf3/q_grad_max_over_median", "q_grad_max_over_median"),
  ("qf3/clip_fraction", "clip_fraction"),
  ("qf3/fm_loss", "fm_loss"),
  ("qf3/q_over_fm", "q_over_fm"),
  ("qf3/grad_norm", "grad_norm"),
)


def qf3_train_dashboard(mean: dict[str, float], outcomes: dict[str, float]) -> dict[str, float]:
  out = {chart: mean[key] for chart, key in TRAIN_PANELS if key in mean}
  for chart, key in EPISODE_PANELS:
    for m in MODES:
      value = outcomes.get(key.format(m=m))
      if value is not None:
        out[f"episodes/{chart}_{m}"] = float(value)
  return out


@dataclass
class Qf3RunnerCfg:
  train_library: str = ""
  eval_library: str | None = None
  init_student: str = ""
  """The DAgger ``student.pt`` to start from (model cfg and weights, normalizers included)."""
  teacher: TeacherCfg = field(default_factory=TeacherCfg)
  """Labels; its checkpoint's world_model.pt and critic.pt make Q_WM."""
  inputs: StudentInputsCfg = field(default_factory=lambda: StudentInputsCfg(mode_probabilities=FPO_MODE_PROBABILITIES))
  qf3: Qf3Cfg = field(default_factory=Qf3Cfg)
  wm_q: WorldModelQCfg = field(default_factory=WorldModelQCfg)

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
  save_interval: int = 50
  eval_interval: int = 100
  eval_start: bool = True
  monitor_samples: int = 16
  log_dir: str | None = None
  run_name: str | None = None
  wandb_project: str = "supermimic_hoi_qf3"
  wandb_mode: str = "online"


def wandb_config(cfg: Qf3RunnerCfg) -> dict:
  q, w = cfg.qf3, cfg.wm_q
  return {
    "init_student": cfg.init_student, "teacher": cfg.teacher.checkpoint, "train_library": cfg.train_library,
    "eval_library": cfg.eval_library, "modes": "/".join(f"{p:g}" for p in cfg.inputs.mode_probabilities),
    "num_envs": cfg.num_envs, "num_steps": q.num_steps, "collect_noise": q.collect_noise_scale,
    "updates_x_batch": f"{q.updates_per_iteration}x{q.batch_size}", "target": q.target, "clip_alpha": q.clip_alpha,
    "fm_weight": q.fm_weight, "fm_loss": q.fm_loss, "q_weight": q.q_weight, "q_grad": q.q_grad, "actor_lr": q.actor_lr,
    "horizon": w.horizon, "gamma": w.gamma, "continuation_grad": w.continuation_grad,
  }  # fmt: skip


class Qf3Runner:
  def __init__(self, cfg: Qf3RunnerCfg, device: str = "cuda:0"):
    if not cfg.train_library or not cfg.teacher.checkpoint or not cfg.init_student:
      raise ValueError("train_library, teacher.checkpoint and init_student are required")
    self.cfg, self.device = cfg, device
    q = cfg.qf3
    torch.manual_seed(cfg.seed)
    self.env, env_cfg = make_env(cfg, device)
    self.raw = self.env.unwrapped
    self.cmd = self.raw.command_manager.get_term("motion")
    self.env.reset()

    self.teacher = Teacher(self.env, cfg.teacher, device)
    self.wm_q = WorldModelQ(self.env, self.teacher, cfg.teacher.checkpoint, cfg.wm_q, device)
    self.student, payload = load_init_student(cfg.init_student, cfg.inputs, device)
    self.model_cfg = self.student.cfg
    self.shape_points = library_shape_points(cfg.train_library, self.model_cfg.object_points).to(device)
    self.inputs = StudentInputs(self.raw, cfg.inputs, self.model_cfg, self.shape_points, seed=cfg.seed)
    self.candidates = self.inputs.candidates
    self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=q.actor_lr, betas=q.betas, weight_decay=q.weight_decay)
    self.replay = DaggerReplay(q.replay_capacity, cfg.inputs.mode_probabilities, q.replay_device, seed=cfg.seed + 3)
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
    self.iteration, self.actor_updates = 0, 0
    self.outcomes = EpisodeOutcomes(MODES, self.raw.step_dt, cfg.outcome_window, device)
    self.reward_scale = self.raw.step_dt if getattr(self.raw.reward_manager, "_scale_by_dt", True) else 1.0
    self._prev_a0: torch.Tensor | None = None
    self._prev_done = torch.ones(cfg.num_envs, dtype=torch.bool, device=device)
    self._stop = False
    n_params = sum(p.numel() for p in self.student.parameters())
    print(
      f"[INFO] QF3 from {cfg.init_student} (iteration {payload.get('iteration')}): {n_params / 1e6:.1f} M parameters, "
      f"{cfg.num_envs} worlds x {q.num_steps} steps, {q.updates_per_iteration} x {q.batch_size} rows per iteration, "
      f"target {q.target}, alpha {q.clip_alpha}, lambda {q.fm_weight}, q weight {q.q_weight}",
      flush=True,
    )

  # ---------------------------------------------------------------- helpers

  def _features(self, td: TensorDict) -> torch.Tensor:
    """The condition feature, the encoder under bf16 autocast (``qf3.bf16``), as fp32."""
    enabled = self.cfg.qf3.bf16 and str(self.device).startswith("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
      feat = self.student.encode_cond(td)
    return feat.float()

  def _expand(self, part: TensorDict) -> TensorDict:
    shape = self.shape_points if self.model_cfg.use_shape else None
    return expand(part, self.candidates, self.model_cfg.num_bodies, shape)

  def _wm_start(self, part: TensorDict) -> TensorDict:
    keys = self.wm_q.keys
    return TensorDict({k: part[WM_PREFIX + k] for k in keys}, batch_size=part.batch_size, device=part.device)

  # --------------------------------------------------------------- collection

  @torch.no_grad()
  def collect(self) -> tuple[TensorDict, dict[str, float]]:
    cfg, q, env, raw = self.cfg, self.cfg.qf3, self.env, self.raw
    n, dev, d = cfg.num_envs, self.device, self.model_cfg.action_dim
    obs = env.get_observations()
    rows = []
    z = lambda: torch.zeros(len(MODES), dtype=torch.float64, device=dev)  # noqa: E731
    acc = {"teacher_err": z(), "rate": z(), "rate_n": z(), "reward": z(), "count": z()}
    nonfinite = 0
    self.student.eval()
    for _ in range(q.num_steps):
      td = self.inputs.observe()
      mode = td[M.MODE]
      label = self.teacher.act(obs)
      start = self.wm_q.start(obs)
      feat = self._features(td)
      noise = torch.randn(n, d, generator=self.gen, device=dev) * q.collect_noise_scale
      action = self.student.sample(feat, noise, q.collect_steps)
      a0 = self.student.sample(feat, torch.zeros(n, d, device=dev))
      valid = torch.isfinite(action).all(-1)
      nonfinite += int((~valid).sum())
      action = torch.where(valid[:, None], action, label)

      acc["teacher_err"].index_add_(0, mode, (a0 - label).square().mean(-1).double())
      acc["count"].index_add_(0, mode, torch.ones(n, dtype=torch.float64, device=dev))
      if self._prev_a0 is not None:
        pair = ~self._prev_done
        acc["rate"].index_add_(0, mode[pair], (a0 - self._prev_a0)[pair].square().sum(-1).double())
        acc["rate_n"].index_add_(0, mode[pair], torch.ones(int(pair.sum()), dtype=torch.float64, device=dev))

      row = compact(td, self.candidates, self.cmd.world_variant)
      row[M.EXPERT_ACTION], row[ACTION], row[VALID] = label, action, valid
      for k, v in start.items():
        row[WM_PREFIX + k] = v
      rows.append(row)

      frames = self.cmd.time_steps.clone()
      length = raw.episode_length_buf.clone()
      obs, rewards, step_dones, _ = env.step(action)
      tm = raw.termination_manager
      done, time_outs = step_dones.bool(), tm.time_outs.bool()
      acc["reward"].index_add_(0, mode, rewards.double() / self.reward_scale)
      terms = {name: tm.get_term(name) for name in tm.active_terms}
      self.outcomes.observe(mode, length + 1, done, tm.terminated, terms)
      if self.sampler is not None:
        clip_end = tm.get_term("motion_end").bool()
        weights = self.sampler.record(frames, rewards, done & ~time_outs, clip_end, time_outs & ~clip_end)
        if weights is not None:
          self.cmd.set_sampling_distribution(weights)
      self._prev_a0, self._prev_done = a0, done
    self.outcomes.end_iteration()

    count = acc["count"].clamp(min=1)
    out = {
      "mean_HOI_reward": float(acc["reward"].sum() / count.sum()),
      "action_teacher_MSE": float(acc["teacher_err"].sum() / count.sum()),
      "action_rate_l2": float(acc["rate"].sum() / acc["rate_n"].sum().clamp(min=1)),
      "nonfinite_actions": float(nonfinite),
    }
    for i, name in enumerate(MODES):
      out[f"reward/{name}"] = float(acc["reward"][i] / count[i])
      out[f"action_mse/{name}"] = float(acc["teacher_err"][i] / count[i])
    return torch.cat(rows, dim=0), out

  # ------------------------------------------------------------------- update

  def _chunk_backward(self, part: TensorDict, rows: int) -> dict[str, float]:
    """Back-propagate one chunk's share of the batch loss (``rows`` in the batch); its monitors."""
    q = self.cfg.qf3
    td = self._expand(part)
    feat = self._features(td)
    target = (part[ACTION] if q.target == "buffer" else part[M.EXPERT_ACTION]).float()
    b, d = target.shape
    eps = torch.randn(b, d, generator=self.gen, device=self.device)
    t = self.student.flow_times((b, 1), self.device, self.gen)
    x0 = self.student.head_x0(feat, (1.0 - t) * eps + t * target, t)
    a_hat = clipped_prediction(x0, target, t, q.clip_alpha)
    weight = part[VALID].float()
    fm = fm_loss(x0, target, t, q.fm_loss)
    loss = q.fm_weight * (fm * weight).sum() / rows
    stats = {"fm_loss": float((fm.detach() * weight).sum() / weight.sum().clamp(min=1))}
    with torch.no_grad():
      offset = (x0 - target).abs()
      unclipped = offset <= (1.0 - t) * q.clip_alpha
      stats["clip_fraction"] = float(1.0 - unclipped.float().mean())
    if q.q_weight > 0:
      value, g = self.wm_q.value_and_grad(self._wm_start(part), a_hat)
      g, extra = transform_q_grad(g, q.q_grad)
      loss = loss + q.q_weight * (q_surrogate(a_hat, g) * weight).sum() / rows
      stats["q_mean"] = float(value.mean())
      stats |= grad_stats(g) | {k: float(v) for k, v in extra.items()}
      with torch.no_grad():  # which term moves the head more, per row (gradients w.r.t. x0)
        fm_grad = 2.0 * (x0 - target) / d
        if q.fm_loss == "velocity":
          fm_grad = fm_grad / (1.0 - t).clamp(min=1e-3).square()
        ratio = (q.q_weight * (g * unclipped).norm(dim=-1)) / (q.fm_weight * fm_grad.norm(dim=-1)).clamp(min=1e-12)
        stats["q_over_fm"] = float(ratio.median())
    loss.backward()
    return stats

  def update(self, rollout: TensorDict) -> dict[str, float]:
    q = self.cfg.qf3
    sums: dict[str, tuple[float, float]] = {}

    def add(key: str, value: float, weight: float = 1.0) -> None:
      v, w = sums.get(key, (0.0, 0.0))
      sums[key] = (v + value * weight, w + weight)

    self.student.train()
    for _ in range(q.updates_per_iteration):
      batch = self.replay.training_batch(rollout, q.batch_size)
      self.optimizer.zero_grad(set_to_none=True)
      for part in batch.split(q.chunk_size):
        share = len(part) / len(batch)
        for key, v in self._chunk_backward(part, len(batch)).items():
          add(key, v, share)
      norm = torch.nn.utils.clip_grad_norm_(self.student.parameters(), q.max_grad_norm)
      if not torch.isfinite(norm):
        self.optimizer.zero_grad(set_to_none=True)
        add("nonfinite_grad", 1.0)
        continue
      self.optimizer.step()
      self.actor_updates += 1
      add("grad_norm", float(norm))
    self.replay.append(rollout)
    return {key: v / max(w, 1e-12) for key, (v, w) in sums.items()}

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
      "qf3": asdict(self.cfg.qf3),
      "wm_q": asdict(self.cfg.wm_q),
    }

  def _trainer_state(self) -> dict:
    return {
      "student": self._student_payload(),
      "optimizer": self.optimizer.state_dict(),
      "sampler": None if self.sampler is None else self.sampler.state_dict(),
      "outcomes": self.outcomes.state_dict(),
      "iteration": self.iteration,
      "actor_updates": self.actor_updates,
      "wandb_run_id": wandb.run.id if wandb.run is not None else None,
      "cfg": asdict(self.cfg),
    }

  def _restore(self, state: dict) -> None:
    self.student.load_state_dict(state["student"]["model"])
    self.optimizer.load_state_dict(state["optimizer"])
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
      print(f"[EVAL] iteration {self.iteration} {summary(result, name)} ({time.time() - t0:.0f} s)", flush=True)
    return row

  def _eval_and_record(self, log_dir: Path, record, save_student: bool) -> None:
    row = self.evaluate()
    dash = fpo_eval_dashboard(row, {})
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
    cfg, q = self.cfg, self.cfg.qf3
    log_dir = Path(cfg.log_dir or Path("logs", "SuperMimic-HOI-G1-student-qf3", time.strftime("%Y-%m-%d_%H-%M-%S")))
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = log_dir / TRAINER_STATE
    state = torch.load(state_path, map_location=self.device, weights_only=False) if state_path.exists() else None
    if state is not None:
      print(f"[INFO] resuming {log_dir} at iteration {state['iteration']} (the replay ring starts empty)", flush=True)
      self._restore(state)
    (log_dir / "qf3_cfg.json").write_text(json.dumps(asdict(cfg), indent=1))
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
        samples_per_s = cfg.num_envs * q.num_steps * cfg.log_interval / (time.time() - t_log)
        mean["iteration_s"] = mean["time/collect_s"] + mean["time/update_s"]
        outcomes = self.outcomes.metrics()
        dash = qf3_train_dashboard(mean, outcomes)
        detail = {f"Train/{key}": v for key, v in mean.items()} | outcomes
        detail["Train/iteration"], detail["Train/actor_updates"] = self.iteration, self.actor_updates
        detail["Train/samples_per_s"] = samples_per_s
        wandb.log(dash, step=self.iteration)
        record({"kind": "train", **dash, **detail})
        success = "/".join(f"{outcomes.get(f'mode/{m}/success_rate', float('nan')):.2f}" for m in MODES)
        print(
          f"[TRAIN] it {self.iteration} upd {self.actor_updates} reward {mean['mean_HOI_reward']:.3f} "
          f"q {mean.get('q_mean', float('nan')):.3f} |g| med {mean.get('q_grad_median', float('nan')):.2e} "
          f"max/med {mean.get('q_grad_max_over_median', float('nan')):.0f} clip {mean.get('clip_fraction', float('nan')):.3f} "
          f"fm {mean.get('fm_loss', float('nan')):.4f} q/fm {mean.get('q_over_fm', float('nan')):.2f} "
          f"act_mse {mean['action_teacher_MSE']:.3f} rate {mean['action_rate_l2']:.4f} success d/v/p {success} "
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
