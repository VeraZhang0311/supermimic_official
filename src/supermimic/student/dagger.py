"""DAgger: distill the privileged HOI teacher into the flow-matching student.

One iteration:

  1. ``steps_per_iteration`` env steps of every world. At each pre-action state the
     teacher labels the action (``Teacher.act``) and the world executes the
     student's action from zero init noise, or, during the warm-up, the teacher's:
     each new episode is teacher-executed with probability beta, which falls
     linearly from 1 to 0 over ``beta_iterations`` (then pure student).
  2. ``updates_per_iteration`` AdamW steps on batches of ``batch_size``: half from
     this rollout, half from the replay ring (only the rollout the first time),
     mode-stratified by ``inputs.mode_probabilities``; each step accumulates ``minibatch_size``
     chunks into one mean flow-matching loss, clips the gradient norm, steps. The object
     point sets get fresh per-point noise (``inputs.shape_noise``) in every batch.
  3. The rollout joins the ring.

The contact student (``object_repr = "points"`` with ``contact_limbs``) adds the
proposer's loss on the hint-free object-mode samples (``FlowStudent.loss``) and is
evaluated in object mode once per ``eval_hints`` source: without hints, with the
oracle's, and with its own proposer's.

The depth student (``object_repr = "depth"``, the default since 2026-12-22) sees the
object through the simulated head camera (``perception``) and gets its object goals as
goal clouds (``goal``); it logs the ``perception/`` and ``goal/`` statistics and is
evaluated in object mode once per ``eval_goals``: the dense goals ("object"), the
countdown goals ("object_sparse"), one goal at the clip's end ("object_final") and the
same without its orientation ("object_final_free").

The student's input normalizers record the collected observations until
``norm_freeze_iteration``. Resets follow the env's ``ReturnSampler`` on the env
rewards (low-return bins more often), as the teacher's training did.
"""

from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import wandb
from tensordict import TensorDict

from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.student import model as M
from supermimic.student.condition import (
  MODES,
  OBJECT_GOAL_FRAMES,
  StudentInputs,
  StudentInputsCfg,
  compact,
  expand,
  mode_probabilities,
  trained_modes,
)
from supermimic.student.episodes import EpisodeOutcomes
from supermimic.student.replay import DaggerReplay
from supermimic.student.shape import library_shape_bank
from supermimic.student.teacher import Teacher, TeacherCfg

TRAINER_STATE = "trainer_state.pt"
STUDENT = "student.pt"
EVAL_CHECKPOINTS = "eval_checkpoints"
PROGRESS = "progress.jsonl"
"""Every logged row with the full detail (per-mode MSE, beta, lr, timings, ``HOI/<object>``
statistics); W&B gets only the dashboard keys."""

# W&B dashboard, laid out like ProtoMotions' multimodal DAgger runs: ``train/``, ``system/``,
# ``mode/<mode>/`` and ``fail_<mode>/`` (``EpisodeOutcomes``), plus ``eval/<mode>/``.
EVAL_DASHBOARD = {
  "success_rate": "body_and_object_pose_pass_rate",
  "body_pass_rate": "phc_pass_rate",
  "object_pass_rate": "object_pose_pass_rate",
  "success_rate_object_position": "body_and_object_position_pass_rate",
  "object_position_pass_rate": "object_position_pass_rate",
  "fell_rate": "fell_rate",
  "first_fail_s": "first_fail_s",
  "body_err_m": "body_err_m/mean",
  "object_pos_err_m": "object_pos_err_m/mean",
  "proposer_hint_rate": "proposer_hint_rate",
  "goal_position_rate": "goal_position_rate",
  "goal_pose_rate": "goal_pose_rate",
  "goal_pos_err_m": "goal_pos_err_m",
  "goal_yaw_err_deg": "goal_yaw_err_deg",
  "goal_turn_ratio": "goal_turn_ratio",
}
PROPOSER_DASHBOARD = ("proposer_time_acc", "proposer_point_hit", "proposer_time_ce", "proposer_point_ce")


def eval_dashboard(row: dict, name: str) -> dict[str, float]:
  """``Eval/<name>/all/...`` of an evaluation row -> ``eval/<name>/...``."""
  out = {}
  for new, old in EVAL_DASHBOARD.items():
    value = row.get(f"Eval/{name}/all/{old}")
    if value is not None:
      out[f"eval/{name}/{new}"] = value
  return out


def _model_cfg() -> M.StudentModelCfg:
  """The current recipe: the deployable depth student (2026-12-22): the object goal
  tokens (goal clouds), the object as the head camera sees it, no planner keyframes."""
  return M.StudentModelCfg(
    object_goal_steps=len(OBJECT_GOAL_FRAMES), object_repr="depth", use_shape=False, keyframe_history=0
  )


def _inputs_cfg() -> StudentInputsCfg:
  return StudentInputsCfg(keyframe_history=0)


def eval_name(mode: int, hints: str = "none") -> str:
  """``object`` without hints, ``object_<source>`` with them (``object_oracle`` ...); a
  depth student's other goals likewise (``object_sparse``, ``object_final`` ...)."""
  return MODES[mode] if hints == "none" else f"{MODES[mode]}_{hints}"


def _gpu_used_mib(device: str) -> float:
  if not torch.cuda.is_available() or not str(device).startswith("cuda"):
    return 0.0
  free, total = torch.cuda.mem_get_info(torch.device(device))
  return (total - free) / 2**20


@dataclass
class DaggerCfg:
  train_library: str = ""
  eval_library: str | None = None
  teacher: TeacherCfg = field(default_factory=TeacherCfg)
  model: M.StudentModelCfg = field(default_factory=_model_cfg)
  inputs: StudentInputsCfg = field(default_factory=_inputs_cfg)

  physics: str = "hw3"
  action_contract: str = "mjlab"
  push: bool = False
  num_envs: int = 4096
  sampling: str = "return"
  """Reset distribution: "return" (the teacher's ReturnSampler on env rewards) or "uniform"."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)

  steps_per_iteration: int = 4
  updates_per_iteration: int = 2
  batch_size: int = 16384
  minibatch_size: int = 2048
  replay_capacity: int = 131072
  replay_device: str = "cuda"
  beta_iterations: int = 1000
  """Teacher-executed share of new episodes: 1 at iteration 0, 0 from here on."""

  lr: float = 1e-4
  lr_warmup_updates: int = 1000
  weight_decay: float = 0.0
  grad_clip: float = 1.0
  bf16: bool = True
  norm_freeze_iteration: int = 2000

  max_iterations: int = 30000
  seed: int = 42
  log_interval: int = 10
  outcome_window: int = 100
  """Iterations whose ended episodes make up the ``mode/`` and ``fail_<mode>/`` rates."""
  save_interval: int = 100
  eval_interval: int = 1000
  eval_teacher: bool = True
  """Play the teacher once through the student's evaluation harness at the start."""
  eval_modes: tuple[str, ...] = ()
  """Modes the evaluation plays (names of ``MODES``); empty: the trained ones."""
  eval_hints: tuple[str, ...] = ("none", "oracle", "proposer")
  """Hint sources of the object-mode evaluation (contact students): "none", "oracle",
  "mirror", "proposer"."""
  eval_goals: tuple[str, ...] = ("dense", "sparse", "final", "final_free")
  """Goals of the object-mode evaluation (depth students): ``condition.GOAL_STYLES``, with
  ``_free`` without the orientation."""
  log_dir: str | None = None
  run_name: str | None = None
  wandb_project: str = "supermimic_hoi_dagger"
  wandb_mode: str = "online"


def _save_atomic(obj: object, path: Path) -> None:
  tmp = path.with_name(path.name + ".tmp")
  torch.save(obj, tmp)
  os.replace(tmp, path)


def load_student(path: str | Path, device: str) -> M.FlowStudent:
  """A saved ``student.pt`` (state dict + model cfg)."""
  payload = torch.load(path, map_location=device, weights_only=False)
  cfg = M.StudentModelCfg(**payload["model_cfg"])
  student = M.FlowStudent(cfg).to(device)
  student.load_state_dict(payload["model"])
  return student


class DaggerRunner:
  def __init__(self, cfg: DaggerCfg, device: str = "cuda:0"):
    from mjlab.tasks.registry import load_env_cfg

    import supermimic.tasks  # noqa: F401
    from supermimic.hoi.env_cfg import configure_hoi_env, configure_hoi_physics
    from supermimic.scripts.train_utils import create_env

    if not cfg.train_library or not cfg.teacher.checkpoint:
      raise ValueError("train_library and teacher.checkpoint are required")
    self.cfg, self.device = cfg, device
    torch.manual_seed(cfg.seed)
    env_cfg = load_env_cfg("SuperMimic-HOI-G1", play=False)
    configure_hoi_env(env_cfg, cfg.train_library)
    configure_hoi_physics(env_cfg, cfg.physics, push=cfg.push, action_contract=cfg.action_contract)
    env_cfg.commands["motion"].sampling_mode = "external" if cfg.sampling == "return" else cfg.sampling
    env_cfg.seed = cfg.seed
    self.env = create_env(env_cfg, cfg.num_envs, device)
    self.raw = self.env.unwrapped
    self.cmd = self.raw.command_manager.get_term("motion")
    self.env.reset()

    self.teacher = Teacher(self.env, cfg.teacher, device)
    self.modes = trained_modes(cfg.inputs)
    self.eval_modes = [MODES.index(m) for m in cfg.eval_modes] if cfg.eval_modes else self.modes
    groups = cfg.inputs.shape_groups if cfg.inputs.noise else 1
    # (variants, groups, points, 3 | 6 with normals); group 0 is the deterministic set the evaluation uses.
    # Depth: the camera's candidate surface points, one set per variant.
    count = cfg.inputs.depth.candidates if cfg.model.depth else cfg.model.object_points
    groups = 1 if cfg.model.depth else groups
    normals = cfg.model.points or cfg.model.depth  # depth: the camera's facing test
    self.shape_bank = library_shape_bank(cfg.train_library, count, groups, normals, outer=cfg.model.depth).to(device)
    self.student = M.FlowStudent(cfg.model).to(device)
    self.inputs = StudentInputs(self.raw, cfg.inputs, cfg.model, self.shape_bank, seed=cfg.seed)
    self.candidates = self.inputs.candidates
    self.optimizer = torch.optim.AdamW(
      self.student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, eps=1e-8
    )
    warm = max(1, cfg.lr_warmup_updates)
    self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda u: min(1.0, (u + 1) / warm))
    self.replay = DaggerReplay(cfg.replay_capacity, mode_probabilities(cfg.inputs), cfg.replay_device)
    self.sampler: ReturnSampler | None = None
    if cfg.sampling == "return":
      max_step_reward = self.raw.step_dt * sum(t.weight for t in env_cfg.rewards.values() if t.weight > 0)
      lib = self.cmd.lib
      self.sampler = ReturnSampler(
        cfg.return_sampler, self.cmd.bin_count, self.cmd.motion.time_step_total, cfg.num_envs,
        max_step_reward, device=device, frame_bins=lib.frame_bin,
      )  # fmt: skip
    self.evaluator = None
    if cfg.eval_library:
      from supermimic.student.evaluate import StudentEvaluator

      self.evaluator = StudentEvaluator(
        self.teacher, cfg.train_library, cfg.eval_library, cfg.inputs, self.shape_bank,
        physics=cfg.physics, action_contract=cfg.action_contract, device=device,
      )  # fmt: skip
    self.gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    self.shape_gen = torch.Generator(device=device).manual_seed(cfg.seed + 2)  # update-time point noise
    self.teacher_exec = torch.ones(cfg.num_envs, dtype=torch.bool, device=device)
    self.iteration, self.updates = 0, 0
    self.outcomes = EpisodeOutcomes(MODES, self.raw.step_dt, cfg.outcome_window, device)
    self._stop = False
    n_params = sum(p.numel() for p in self.student.parameters())
    print(
      f"[INFO] student: {n_params / 1e6:.1f} M parameters, {cfg.num_envs} worlds, modes "
      f"{'/'.join(MODES[m] for m in self.modes)}, {self.shape_bank.shape[1]} point sets per object, "
      f"teacher {cfg.teacher.checkpoint}"
    )

  # ----------------------------------------------------------------- schedule

  def beta(self, iteration: int) -> float:
    if self.cfg.beta_iterations <= 0:
      return 0.0
    return max(0.0, 1.0 - iteration / self.cfg.beta_iterations)

  # --------------------------------------------------------------- collection

  @torch.no_grad()
  def collect(self) -> tuple[TensorDict, dict[str, float]]:
    cfg, env, raw = self.cfg, self.env, self.raw
    n = cfg.num_envs
    record = self.iteration < cfg.norm_freeze_iteration
    beta = self.beta(self.iteration)
    obs = env.get_observations()
    m = len(MODES)
    rows, stats = [], {"act_err": torch.zeros(m, device=self.device), "act_n": torch.zeros(m, device=self.device)}
    reward_sum = torch.zeros((), device=self.device)
    self.student.eval()
    for _ in range(cfg.steps_per_iteration):
      td = self.inputs.observe()
      if record:
        self.student.record_normalization(td)
      label = self.teacher.act(obs).clone()
      action = self.student.act(td)
      bad = ~torch.isfinite(action).all(-1)
      action = torch.where(bad[:, None], label, action)
      err = (action - label).square().mean(-1)
      mode = td[M.MODE]
      stats["act_err"].index_add_(0, mode, err)
      stats["act_n"].index_add_(0, mode, torch.ones_like(err))
      if M.HINT_MASK in td.keys():
        obj = (td[M.OBJECT_GOAL_MASK].amax(-1) > 0.5).float()
        shown = td[M.HINT_MASK].sum(-1)
        stats.setdefault("hint_obj", torch.zeros((), device=self.device)).add_(obj.sum())
        stats.setdefault("hint_limbs", torch.zeros((), device=self.device)).add_((shown * obj).sum())
        stats.setdefault("hint_free", torch.zeros((), device=self.device)).add_(((shown == 0).float() * obj).sum())
        coming = (td[M.LABEL_BIN] < self.cfg.model.contact_bins).float().sum(-1)
        stats.setdefault("hint_coming", torch.zeros((), device=self.device)).add_((coming * obj).sum())
      executed = torch.where(self.teacher_exec[:, None], label, action)
      row = compact(td, self.candidates, self.cmd.world_variant, self.inputs.shape_group)
      row[M.EXPERT_ACTION] = label
      rows.append(row)
      frames = self.cmd.time_steps.clone()
      length = raw.episode_length_buf.clone()
      obs, rewards, dones, extras = env.step(executed)
      tm = raw.termination_manager
      done = dones.bool()
      truncated = tm.time_outs.bool()
      reward_sum += rewards.sum()
      terms = {name: tm.get_term(name) for name in tm.active_terms}
      self.outcomes.observe(mode, length + 1, done, tm.terminated, terms)
      if self.sampler is not None:
        clip_end = tm.get_term("motion_end").bool()
        weights = self.sampler.record(frames, rewards, done & ~truncated, clip_end, truncated & ~clip_end)
        if weights is not None:
          self.cmd.set_sampling_distribution(weights)
      if bool(done.any()):
        self.teacher_exec[done] = torch.rand(int(done.sum()), generator=self.gen, device=self.device) < beta
    rollout = torch.cat(rows, dim=0)
    self.outcomes.end_iteration()
    # The env's step reward is scaled by dt (mjlab's default): report the weighted
    # sum of the reward terms per step.
    scale = raw.step_dt if getattr(raw.reward_manager, "_scale_by_dt", True) else 1.0
    out = {
      "beta": beta,
      "teacher_exec_frac": float(self.teacher_exec.float().mean()),
      "action_teacher_MSE": float(stats["act_err"].sum() / stats["act_n"].sum().clamp(min=1)),
      "mean_HOI_reward": float(reward_sum) / (cfg.steps_per_iteration * n) / scale,
    }
    err = stats["act_err"] / stats["act_n"].clamp(min=1)
    for i in self.modes:
      out[f"action_mse/{MODES[i]}"] = float(err[i])
    if cfg.model.depth:
      out.update(self.inputs.camera.pop_stats())
      out.update(self.inputs.pop_goal_stats())
    if "hint_obj" in stats:
      obj = float(stats["hint_obj"].clamp(min=1))
      out["hint/shown_limbs"] = float(stats["hint_limbs"]) / obj
      out["hint/free_share"] = float(stats["hint_free"]) / obj
      out["hint/labelled_limbs"] = float(stats["hint_coming"]) / obj
    return rollout, out

  # ------------------------------------------------------------------- update

  def update(self, rollout: TensorDict) -> dict[str, float]:
    cfg = self.cfg
    self.student.train()
    logs = {"loss": 0.0, "x0_err": 0.0, "grad_norm": 0.0}
    for _ in range(cfg.updates_per_iteration):
      batch = self.replay.training_batch(rollout, cfg.batch_size)
      self.optimizer.zero_grad(set_to_none=True)
      total = len(batch)
      sums: dict[str, float] = {}
      for lo in range(0, total, cfg.minibatch_size):
        part = batch[lo : lo + cfg.minibatch_size]
        td = expand(
          part, self.candidates, cfg.model.num_bodies, self.shape_bank if cfg.model.use_shape else None,
          cfg.inputs.shape_noise if cfg.inputs.noise else 0.0, self.shape_gen,
        )  # fmt: skip
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16 and self.device.startswith("cuda")):
          loss, info = self.student.loss(td, part[M.EXPERT_ACTION].float())
        (loss * (len(part) / total)).backward()
        for k, v in info.items():
          sums[k] = sums.get(k, 0.0) + float(v) * len(part)
      norm = torch.nn.utils.clip_grad_norm_(self.student.parameters(), cfg.grad_clip)
      if not torch.isfinite(norm):
        self.optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("non-finite gradient; optimizer not stepped")
      self.optimizer.step()
      self.scheduler.step()
      self.updates += 1
      for k, v in sums.items():
        logs[k] = logs.get(k, 0.0) + v / total / cfg.updates_per_iteration
      logs["grad_norm"] += float(norm) / cfg.updates_per_iteration
    counts = torch.bincount(batch[M.MODE].long(), minlength=len(MODES)).float()
    for i in self.modes:
      logs[f"batch_share/{MODES[i]}"] = float(counts[i] / counts.sum())
    logs["lr"] = self.scheduler.get_last_lr()[0]
    return logs

  # ------------------------------------------------------------- checkpoints

  def _student_payload(self) -> dict:
    return {
      "model": self.student.state_dict(),
      "model_cfg": asdict(self.cfg.model),
      "inputs_cfg": asdict(self.cfg.inputs),
      "iteration": self.iteration,
      "updates": self.updates,
      "teacher": self.cfg.teacher.checkpoint,
    }

  def _trainer_state(self) -> dict:
    return {
      "student": self._student_payload(),
      "optimizer": self.optimizer.state_dict(),
      "scheduler": self.scheduler.state_dict(),
      "sampler": None if self.sampler is None else self.sampler.state_dict(),
      "outcomes": self.outcomes.state_dict(),
      "iteration": self.iteration,
      "updates": self.updates,
      "wandb_run_id": wandb.run.id if wandb.run is not None else None,
      "cfg": asdict(self.cfg),
    }

  def _restore(self, state: dict) -> None:
    self.student.load_state_dict(state["student"]["model"])
    self.optimizer.load_state_dict(state["optimizer"])
    self.scheduler.load_state_dict(state["scheduler"])
    if self.sampler is not None and state["sampler"] is not None:
      self.sampler.load_state_dict(state["sampler"])
      self.cmd.set_sampling_distribution(self.sampler._distribution())
    if state.get("outcomes") is not None:  # absent in states saved before the dashboard
      self.outcomes.load_state_dict(state["outcomes"])
    self.iteration, self.updates = state["iteration"], state["updates"]
    beta = self.beta(self.iteration)
    self.teacher_exec = torch.rand(self.cfg.num_envs, generator=self.gen, device=self.device) < beta

  def _mode_metrics(self) -> dict[str, float]:
    """``EpisodeOutcomes.metrics`` of the trained modes only."""
    skip = tuple(f"{prefix}{MODES[m]}/" for m in range(len(MODES)) if m not in self.modes for prefix in ("mode/", "fail_"))
    return {k: v for k, v in self.outcomes.metrics().items() if not k.startswith(skip)}

  def _request_stop(self, signum, frame) -> None:
    del signum, frame
    self._stop = True

  # --------------------------------------------------------------------- eval

  def evaluate(self) -> dict:
    from supermimic.student.evaluate import summary

    row = {}
    for mode, hints in self.eval_runs():
      name = eval_name(mode, hints)
      t0 = time.time()
      if self.cfg.model.depth:
        result = self.evaluator.run_student(self.student, mode, goal="dense" if hints == "none" else hints)
      else:
        result = self.evaluator.run_student(self.student, mode, hints=hints)
      row.update(result)
      print(f"[EVAL] iteration {self.iteration} {summary(result, name)} ({time.time() - t0:.0f} s)", flush=True)
    return row

  def eval_runs(self) -> list[tuple[int, str]]:
    """(mode, hint source) of each evaluation: the object mode once per ``eval_hints`` for
    a contact student and once per ``eval_goals`` for a depth student (its goal in place
    of the hint source, "none" the dense goals), every other mode once."""
    from supermimic.student.condition import OBJECT

    out = []
    for mode in self.eval_modes:
      hints = ("none",)
      if mode == OBJECT and self.cfg.model.contact_limbs:
        hints = self.cfg.eval_hints
      elif mode == OBJECT and self.cfg.model.depth:
        hints = tuple("none" if g == "dense" else g for g in self.cfg.eval_goals)
      out += [(mode, h) for h in hints]
    return out

  # ---------------------------------------------------------------------- run

  def run(self) -> None:
    cfg = self.cfg
    log_dir = Path(cfg.log_dir or Path("logs", "SuperMimic-HOI-G1-student", time.strftime("%Y-%m-%d_%H-%M-%S")))
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = log_dir / TRAINER_STATE
    state = torch.load(state_path, map_location=self.device, weights_only=False) if state_path.exists() else None
    if state is not None:
      print(f"[INFO] resuming {log_dir} at iteration {state['iteration']}", flush=True)
      self._restore(state)
    (log_dir / "dagger_cfg.json").write_text(json.dumps(asdict(cfg), indent=1))
    wandb.init(
      project=cfg.wandb_project, name=cfg.run_name, config={"dagger_cfg": asdict(cfg)}, dir=str(log_dir),
      id=None if state is None else state["wandb_run_id"], resume="allow", mode=cfg.wandb_mode,
    )  # fmt: skip
    previous = signal.signal(signal.SIGTERM, self._request_stop)
    progress = log_dir / PROGRESS

    def record(row: dict) -> None:
      with progress.open("a") as f:
        f.write(json.dumps(row, default=float) + "\n")

    if state is None and self.evaluator is not None and cfg.eval_teacher:
      t0 = time.time()
      row = self.evaluator.run_teacher()
      from supermimic.student.evaluate import summary

      print(f"[EVAL] {summary(row, 'teacher')} ({time.time() - t0:.0f} s)", flush=True)
      dash = eval_dashboard(row, "teacher")
      wandb.log(dash, step=0)
      record({"kind": "eval", "train/iteration": 0, **dash})
      full = {k: v for k, v in row.items() if not k.endswith("clips_table")}
      (log_dir / "eval_teacher.json").write_text(json.dumps(full, default=float))
    del state

    window: dict[str, list[float]] = {}
    t_log = time.time()
    while self.iteration < cfg.max_iterations:
      t0 = time.time()
      rollout, collect_logs = self.collect()
      t1 = time.time()
      update_logs = self.update(rollout)
      self.replay.append(rollout)
      t2 = time.time()
      self.iteration += 1
      for k, v in {**collect_logs, **update_logs, "time/collect_s": t1 - t0, "time/update_s": t2 - t1}.items():
        window.setdefault(k, []).append(v)

      if self.iteration % cfg.log_interval == 0:
        mean = {k: float(np.mean(v)) for k, v in window.items()}
        samples_per_s = cfg.num_envs * cfg.steps_per_iteration * cfg.log_interval / (time.time() - t_log)
        dash = {
          "train/iteration": self.iteration,
          "train/learner_updates": self.updates,
          "train/loss": mean["loss"],
          "train/grad_norm": mean["grad_norm"],
          "train/action_teacher_MSE": mean["action_teacher_MSE"],
          "train/mean_HOI_reward": mean["mean_HOI_reward"],
          **{f"train/{k}": mean[k] for k in PROPOSER_DASHBOARD if k in mean},
          **{f"train/{k}": v for k, v in mean.items() if k.startswith("hint/")},
          **{k: v for k, v in mean.items() if k.startswith(("perception/", "goal/"))},
          "system/iteration_s": mean["time/collect_s"] + mean["time/update_s"],
          "system/GPU_MiB": _gpu_used_mib(self.device),
          **self._mode_metrics(),
        }
        detail = {f"Train/{k}": v for k, v in mean.items()}
        detail["Train/replay"] = self.replay.count
        detail["Train/normalizers_frozen"] = float(self.iteration >= cfg.norm_freeze_iteration)
        detail["Train/samples_per_s"] = samples_per_s
        detail.update(self.cmd.log_stats() if hasattr(self.cmd, "log_stats") else {})
        wandb.log(dash, step=self.iteration)
        record({"kind": "train", **dash, **detail})
        names = [MODES[m] for m in self.modes]
        tag = "/".join(n[0] for n in names)
        per_mode = "/".join(f"{mean[f'action_mse/{n}']:.3f}" for n in names)
        success = "/".join(f"{dash.get(f'mode/{n}/success_rate', float('nan')):.2f}" for n in names)
        print(
          f"[TRAIN] it {self.iteration} upd {self.updates} loss {mean['loss']:.4f} "
          f"act_mse {mean['action_teacher_MSE']:.3f} ({tag} {per_mode}) reward {mean['mean_HOI_reward']:.3f} "
          f"success {tag} {success} beta {mean['beta']:.2f} {samples_per_s:.0f} samples/s",
          flush=True,
        )
        window.clear()
        t_log = time.time()

      if self.evaluator is not None and self.iteration % cfg.eval_interval == 0:
        row = self.evaluate()
        dash = {k: v for m, hint in self.eval_runs() for k, v in eval_dashboard(row, eval_name(m, hint)).items()}
        wandb.log(dash, step=self.iteration)
        record({"kind": "eval", "train/iteration": self.iteration, **dash})
        eval_dir = log_dir / EVAL_CHECKPOINTS / f"iter_{self.iteration:06d}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self._student_payload(), eval_dir / STUDENT)
        tables = {k: v for k, v in row.items() if k.endswith("clips_table")}
        (eval_dir / "eval_clips.json").write_text(
          json.dumps({k: {"columns": t.columns, "data": t.data} for k, t in tables.items()}, default=str)
        )
        full = {k: v for k, v in row.items() if not k.endswith("clips_table")}
        (eval_dir / "eval_metrics.json").write_text(json.dumps(full, default=float))
      if self.iteration % cfg.save_interval == 0 or self._stop or self.iteration == cfg.max_iterations:
        _save_atomic(self._student_payload(), log_dir / STUDENT)
        _save_atomic(self._trainer_state(), state_path)
      if self._stop:
        print(f"[INFO] SIGTERM: saved {state_path} after iteration {self.iteration}", flush=True)
        wandb.mark_preempting()
        break
    signal.signal(signal.SIGTERM, previous)
    wandb.finish()
