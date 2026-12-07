"""Protected evaluation of the student, per input mode, scored like the teacher.

``HoiEvaluator`` (``supermimic.hoi.evaluate``) builds the eval env (one world per
held-out clip, nominal physics, first allowed start frame, no early terminations,
seed 42) and scores every clip; here the student plays it in one forced mode with
clean inputs (no sensor noise), every planner part visible with its rotation and
zero flow init noise, as ProtoMotions' keyframe evaluation does. The planner
deadlines follow the training rule from a fixed seed. The same evaluator plays the
teacher (``run_teacher``) to check the harness against its repeat evaluations.

``run_student(..., gate=KeyframeGate(...))`` gates the planner's keyframes on
completion (``supermimic.student.condition.KeyframeGate``) and adds per clip
``gate_*`` fields and per group ``gate/*`` scalars (``summarize_gate``).

``run_student(..., monitor_samples=K)`` adds three ``all`` scalars over the scored
steps: ``action_rate_l2`` (squared change of the executed action between consecutive
steps, summed over joints, as the env's ``action_rate_l2`` term), ``action_spread``
(per-joint std of K actions sampled from N(0, I) init noise by the same sampler, mean
over joints: how wide the policy is) and ``mean_reward`` (the env reward per step,
without mjlab's dt scaling).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

from supermimic.hoi.evaluate import EVAL_SEED, HoiEvaluator
from supermimic.student.condition import (
  GATE_STATS,
  KEYFRAME_RULES,
  MODES,
  KeyframeGate,
  StudentInputs,
  StudentInputsCfg,
)

if TYPE_CHECKING:
  from supermimic.student.model import FlowStudent
  from supermimic.student.teacher import Teacher


class StudentEvaluator(HoiEvaluator):
  def __init__(
    self,
    teacher: Teacher,
    train_library: str,
    library: str,
    inputs_cfg: StudentInputsCfg,
    shape_points: torch.Tensor,
    physics: str = "hw3",
    action_contract: str = "mjlab",
    device: str = "cuda:0",
  ):
    runner = SimpleNamespace(  # what HoiEvaluator reads from a SuperMimicRunner
      device=device,
      cfg=SimpleNamespace(
        hoi_physics=physics, hoi_action_contract=action_contract, representation="hoi_gencoord", actor_obs="rep_state"
      ),
      _sim_context=teacher.sim_context,
      _num_goals=teacher.num_goals,
      motion_cmd=SimpleNamespace(lib=SimpleNamespace(root=train_library)),
      policy_learner=SimpleNamespace(actor=teacher.actor, ema_actor=teacher.actor),
    )
    super().__init__(runner, library)
    self.inputs_cfg = replace(inputs_cfg, noise=False)
    self.shape_points = shape_points

  def run_teacher(self) -> dict:
    return _rename(super().run(), "teacher")

  @torch.inference_mode()
  def run_student(
    self,
    student: FlowStudent,
    mode: int,
    gate: KeyframeGate | None = None,
    noise_scale: float = 0.0,
    monitor_samples: int = 0,
  ) -> dict:
    """Play every clip once in ``mode`` (0 dense, 1 vr3pt, 2 planner), the planner's
    keyframes gated on completion when ``gate`` is given, each action sampled from
    ``noise_scale`` x N(0, I) flow init noise (0: the deterministic recipe). With
    ``monitor_samples`` K > 0, also the action rate, the spread of K noise-1 samples and
    the reward (see the module doc)."""
    import wandb

    env, raw = self.env, self.env.unwrapped
    robot, obj = raw.scene["robot"], self.cmd.object
    tm = raw.termination_manager
    was_training = student.training
    student.eval()
    inputs = StudentInputs(
      raw, self.inputs_cfg, student.cfg, self.shape_points, seed=EVAL_SEED + mode, forced_mode=mode, all_visible=True,
      gate=gate,
    )  # fmt: skip
    self.inputs = inputs  # read by recording subclasses (tools/hoi/render_student.py)
    env.reset()
    n = env.num_envs
    active = torch.ones(n, dtype=torch.bool, device=raw.device)
    diverged = torch.zeros_like(active)
    rec = {k: [] for k in (*self._diagnostics(), "pelvis_drop_m", "ref_time_s", "valid")}
    origins = raw.scene.env_origins
    steps = self.max_steps
    if gate is not None:
      # Each hold replays at most rewind_s; keyframes come at least the rule's shortest interval apart.
      shortest = min(lo for lo, _ in KEYFRAME_RULES[self.inputs_cfg.keyframe_rule])
      keyframes = self.max_steps // max(1, round(shortest / self.dt)) + 1
      steps += gate.max_holds * round(gate.rewind_s / self.dt) * keyframes
      stats = {k: torch.zeros(n, dtype=torch.long, device=raw.device) for k in GATE_STATS}
    monitor = _Monitor(n, raw.step_dt if getattr(raw.reward_manager, "_scale_by_dt", True) else 1.0, raw.device)
    for _ in range(steps):
      if not bool(active.any()):
        break
      td = inputs.observe()
      if monitor_samples > 0:
        action = monitor.act(student, td, noise_scale, monitor_samples, active)
      else:
        action = student.act(td, noise_scale)
      _, rewards, dones, _ = env.step(action)
      if monitor_samples > 0:
        monitor.reward(rewards, active)
      finite = torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(obj.data.root_link_pos_w).all(-1)
      if "nonfinite_state" in tm.active_terms:
        finite &= ~tm.get_term("nonfinite_state").bool()
      diverged |= active & ~finite
      valid = active & ~dones.bool() & finite
      self._record(rec, valid, robot, obj, origins)
      if gate is not None:  # a world that just ended keeps its counters until its next observe()
        ended = active & ~valid
        for k in GATE_STATS:
          stats[k] = torch.where(ended, inputs.gate_state.stats[k], stats[k])
      active &= valid
    student.train(was_training)
    extra_scalars = monitor.scalars() if monitor_samples > 0 else {}
    if gate is None:
      return _rename(self._report(rec, diverged.cpu().numpy(), wandb) | extra_scalars, MODES[mode])
    for k in GATE_STATS:  # worlds still playing when the step budget ran out
      stats[k] = torch.where(active, inputs.gate_state.stats[k], stats[k])
    scored = torch.stack(rec["valid"]).sum(0).cpu().numpy()
    extra = _gate_fields({k: v.cpu().numpy() for k, v in stats.items()}, scored, self.clip_frames - self.start_frame)
    row = self._report(rec, diverged.cpu().numpy(), wandb, extra)
    row |= {f"Eval/{k}": v for k, v in summarize_gate(self.last_clips).items()}
    return _rename(row | extra_scalars, MODES[mode])

  @staticmethod
  def _diagnostics() -> tuple[str, ...]:
    from supermimic.hoi.evaluate import DIAGNOSTICS

    return DIAGNOSTICS


class _Monitor:
  """``run_student``'s ``monitor_samples`` statistics, accumulated over the worlds
  still playing (``active`` when the action is chosen)."""

  def __init__(self, n: int, reward_scale: float, device):
    self.reward_scale = reward_scale
    self.prev = None
    self.had_prev = torch.zeros(n, dtype=torch.bool, device=device)
    self.sums = torch.zeros(3, dtype=torch.float64, device=device)  # rate, spread, reward
    self.counts = torch.zeros(3, dtype=torch.float64, device=device)

  def act(self, student: FlowStudent, td, noise_scale: float, samples: int, active: torch.Tensor) -> torch.Tensor:
    feat = student.encode_cond(td)
    n, d = feat.shape[0], student.cfg.action_dim
    start = torch.zeros(n, d, device=feat.device)
    if noise_scale > 0:
      start = torch.randn(n, d, device=feat.device) * noise_scale
    action = student.sample(feat, start)
    noisy = student.sample(feat.repeat(samples, 1), torch.randn(samples * n, d, device=feat.device))
    spread = noisy.view(samples, n, d).std(0).mean(-1)
    self._add(1, spread, active)
    if self.prev is not None:
      self._add(0, (action - self.prev).square().sum(-1), active & self.had_prev)
    self.prev, self.had_prev = action, active.clone()
    return action

  def reward(self, rewards: torch.Tensor, active: torch.Tensor) -> None:
    self._add(2, rewards.float() / self.reward_scale, active)

  def _add(self, i: int, values: torch.Tensor, mask: torch.Tensor) -> None:
    keep = mask & torch.isfinite(values)
    self.sums[i] += values[keep].double().sum()
    self.counts[i] += keep.sum()

  def scalars(self) -> dict[str, float]:
    mean = (self.sums / self.counts.clamp(min=1)).tolist()
    return {"Eval/all/action_rate_l2": mean[0], "Eval/all/action_spread": mean[1], "Eval/all/mean_reward": mean[2]}


GATE_FIELDS = (
  "gate_checked", "gate_first", "gate_reached", "gate_holds", "gate_completed", "gate_clean", "gate_time_ratio",
)  # fmt: skip


def _gate_fields(stats: dict[str, np.ndarray], scored_frames: np.ndarray, frames: np.ndarray) -> list[dict]:
  """Per clip: keyframes settled / reached first time / reached, holds, whether the final
  keyframe was reached (``completed``), and every keyframe too (``clean``), and the
  scored frames over the ungated count (the clip's frames from its start, less the last)."""
  out = []
  for c in range(len(scored_frames)):
    checked, reached = int(stats["checked"][c]), int(stats["reached"][c])
    completed = bool(stats["completed"][c])
    out.append({
      "gate_checked": checked, "gate_first": int(stats["first"][c]), "gate_reached": reached,
      "gate_holds": int(stats["holds"][c]), "gate_completed": completed,
      "gate_clean": completed and reached == checked,
      "gate_time_ratio": float(scored_frames[c]) / max(1, int(frames[c]) - 1),
    })  # fmt: skip
  return out


def summarize_gate(clips: list[dict]) -> dict[str, float]:
  """``<group>/gate/<stat>`` over the scored clips (groups as ``summarize``): the
  completed and clean rates, the fraction of keyframes reached at all and at the first
  deadline, holds per clip and the mean time ratio."""
  groups: dict[str, list[dict]] = {"all": clips}
  for c in clips:
    groups.setdefault(c["type"], []).append(c)
    groups.setdefault(c["kind"], []).append(c)
  out: dict[str, float] = {}
  for g, all_cs in groups.items():
    cs = [c for c in all_cs if c["scored"]]
    if not cs:
      continue
    checked = max(1, sum(c["gate_checked"] for c in cs))
    out[f"{g}/gate/completed_rate"] = float(np.mean([c["gate_completed"] for c in cs]))
    out[f"{g}/gate/clean_rate"] = float(np.mean([c["gate_clean"] for c in cs]))
    out[f"{g}/gate/keyframe_reach_rate"] = sum(c["gate_reached"] for c in cs) / checked
    out[f"{g}/gate/keyframe_first_rate"] = sum(c["gate_first"] for c in cs) / checked
    out[f"{g}/gate/holds_per_clip"] = float(np.mean([c["gate_holds"] for c in cs]))
    out[f"{g}/gate/time_ratio"] = float(np.mean([c["gate_time_ratio"] for c in cs]))
  return out


def _rename(row: dict, name: str) -> dict:
  """``Eval/<group>/...`` -> ``Eval/<name>/<group>/...``."""
  return {f"Eval/{name}/{k[len('Eval/') :]}": v for k, v in row.items()}


def summary(row: dict, name: str) -> str:
  g = f"Eval/{name}/all"
  clips = row.get(f"{g}/clips", np.nan) - row.get(f"{g}/unscored_clips", 0.0)
  both = row.get(f"{g}/body_and_object_pose_pass_rate", np.nan)
  both_pos = row.get(f"{g}/body_and_object_position_pass_rate", np.nan)
  return (
    f"{name}: both {both * clips:.0f}/{clips:.0f} ({both:.2f}), both (object position only) "
    f"{both_pos * clips:.0f}/{clips:.0f} ({both_pos:.2f}), body {row.get(f'{g}/phc_pass_rate', np.nan):.2f}, "
    f"object {row.get(f'{g}/object_pose_pass_rate', np.nan):.2f}, fell {row.get(f'{g}/fell_rate', np.nan):.2f}, "
    f"body err {row.get(f'{g}/body_err_m/mean', np.nan):.3f} m, "
    f"object err {row.get(f'{g}/object_pos_err_m/mean', np.nan):.3f} m"
  ) + (
    f", gate: completed {row[f'{g}/gate/completed_rate'] * clips:.0f}/{clips:.0f}, clean "
    f"{row[f'{g}/gate/clean_rate'] * clips:.0f}/{clips:.0f}, keyframes reached {row[f'{g}/gate/keyframe_reach_rate']:.2f} "
    f"(first {row[f'{g}/gate/keyframe_first_rate']:.2f}), holds {row[f'{g}/gate/holds_per_clip']:.1f}/clip, "
    f"time x{row[f'{g}/gate/time_ratio']:.2f}"
    if f"{g}/gate/completed_rate" in row
    else ""
  )
