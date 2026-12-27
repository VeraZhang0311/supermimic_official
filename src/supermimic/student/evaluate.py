"""Protected evaluation of the student, per input mode, scored like the teacher.

``HoiEvaluator`` (``supermimic.hoi.evaluate``) builds the eval env (one world per
held-out clip, nominal physics, first allowed start frame, no early terminations,
seed 42) and scores every clip; here the student plays it in one forced mode with
clean inputs (no sensor noise), every planner part visible with its rotation and
zero flow init noise, as ProtoMotions' keyframe evaluation does. The planner
deadlines follow the training rule from a fixed seed. The same evaluator plays the
teacher (``run_teacher``) to check the harness against its repeat evaluations.

A contact student plays the object mode with ``hints`` from "none", "oracle", "mirror"
(``StudentInputs``) or "proposer": at each hint decision its own proposer, from a
hint-free pass, sets the hints (argmax); the row is named ``object_<hints>`` and adds
``proposer_hint_rate`` (limb decisions that gave a hint).

A depth student plays the object mode with a ``goal`` (``condition.GOAL_STYLES``): the
dense goals ("object"), the countdown goals ("object_sparse") or one goal at the clip's
last frame ("object_final", what a user's click or an agent's order gives); ``_free``
hides the orientation ("object_final_free"). Its camera is clean (no noise, the nominal
latency). ``goal_turn`` turns the goals by an extra angle about the vertical: a policy
that reads the orientation from the goal cloud turns the object with it.

Besides following the reference in time, every student row scores where the object ends
(the clip's last scored frame, against the reference there, turned by ``goal_turn``):

  goal_position_rate  the object within 0.2 m, the robot not fallen
  goal_pose_rate      and its remaining turn about the vertical within 30 degrees
  goal_pos_err_m, goal_yaw_err_deg   the clip means
  goal_turn_ratio     over the clips that ask for a turn of at least 30 degrees: the turn
                      made in the asked direction over the turn asked (sums over clips)

``run_student(..., gate=KeyframeGate(...))`` gates the planner's keyframes on
completion (``supermimic.student.condition.KeyframeGate``) and adds per clip
``gate_*`` fields and per group ``gate/*`` scalars (``summarize_gate``).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_inv, quat_mul

from supermimic.hoi.evaluate import EVAL_SEED, OBJECT_POS_FAIL_M, HoiEvaluator
from supermimic.student.condition import (
  GATE_STATS,
  KEYFRAME_RULES,
  MODES,
  OBJECT,
  KeyframeGate,
  StudentInputs,
  StudentInputsCfg,
)
from supermimic.student.perception import yaw_twist

GOAL_YAW_DEG = 30.0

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
    self, student: FlowStudent, mode: int, gate: KeyframeGate | None = None, noise_scale: float = 0.0,
    hints: str = "none", goal: str = "dense", goal_turn: float = 0.0,
  ) -> dict:
    """Play every clip once in ``mode`` (0 dense, 1 vr3pt, 2 planner, 3 object), the planner's
    keyframes gated on completion when ``gate`` is given, each action sampled from
    ``noise_scale`` x N(0, I) flow init noise (0: the deterministic recipe), a contact
    student's object mode with ``hints``, a depth student's with ``goal`` and an extra
    ``goal_turn`` (rad) (module doc)."""
    import wandb

    from supermimic.student import model as M

    hinted = bool(student.cfg.contact_limbs) and mode == OBJECT
    if hints != "none" and not hinted:
      raise ValueError("hints need a contact student in object mode")
    if (goal != "dense" or goal_turn) and not (student.cfg.depth and mode == OBJECT):
      raise ValueError("goal styles need a depth student in object mode")
    name = MODES[mode] if hints == "none" else f"{MODES[mode]}_{hints}"
    name = name if goal == "dense" else f"{MODES[mode]}_{goal}"
    source = None if not student.cfg.contact_limbs else ("external" if hints == "proposer" else hints)

    env, raw = self.env, self.env.unwrapped
    robot, obj = raw.scene["robot"], self.cmd.object
    tm = raw.termination_manager
    was_training = student.training
    student.eval()
    inputs = StudentInputs(
      raw, self.inputs_cfg, student.cfg, self.shape_points, seed=EVAL_SEED + mode, forced_mode=mode, all_visible=True,
      gate=gate, hints=source, goal_style=goal.removesuffix("_free") if student.cfg.depth else None,
      goal_oriented=not goal.endswith("_free") if student.cfg.depth else None, goal_turn=goal_turn,
    )  # fmt: skip
    decisions = torch.zeros((), device=raw.device)
    given = torch.zeros((), device=raw.device)
    self.inputs = inputs  # read by recording subclasses (tools/hoi/render_student.py)
    env.reset()
    n = env.num_envs
    active = torch.ones(n, dtype=torch.bool, device=raw.device)
    diverged = torch.zeros_like(active)
    rec = {k: [] for k in (*self._diagnostics(), "pelvis_drop_m", "ref_time_s", "valid")}
    origins = raw.scene.env_origins
    start_quat = obj.data.root_link_quat_w.clone()
    end = {k: torch.full((n,), torch.nan, device=raw.device) for k in ("pos_err", "yaw_err", "asked", "turned")}
    steps = self.max_steps
    if gate is not None:
      # Each hold replays at most rewind_s; keyframes come at least the rule's shortest interval apart.
      shortest = min(lo for lo, _ in KEYFRAME_RULES[self.inputs_cfg.keyframe_rule])
      keyframes = self.max_steps // max(1, round(shortest / self.dt)) + 1
      steps += gate.max_holds * round(gate.rewind_s / self.dt) * keyframes
      stats = {k: torch.zeros(n, dtype=torch.long, device=raw.device) for k in GATE_STATS}
    for _ in range(steps):
      if not bool(active.any()):
        break
      td = inputs.observe()
      if hints == "proposer":
        due = torch.nonzero(inputs.hint_due & active).flatten()
        if len(due):
          proposal = student.propose(td[due])
          inputs.set_hints(td, due, proposal)
          decisions += proposal[M.HINT_MASK].numel()
          given += proposal[M.HINT_MASK].sum()
      action = student.act(td, noise_scale)
      _, _, dones, _ = env.step(action)
      finite = torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(obj.data.root_link_pos_w).all(-1)
      if "nonfinite_state" in tm.active_terms:
        finite &= ~tm.get_term("nonfinite_state").bool()
      diverged |= active & ~finite
      valid = active & ~dones.bool() & finite
      self._record(rec, valid, robot, obj, origins)
      t, now = self.cmd.time_steps, obj.data.root_link_quat_w
      ref = self.cmd.lib.object_quat_w[t]
      state = {
        "pos_err": (obj.data.root_link_pos_w - origins - self.cmd.lib.object_pos_w[t]).norm(dim=-1),
        "yaw_err": _wrap(yaw_twist(quat_mul(ref, quat_inv(now))) + goal_turn),
        "asked": _wrap(yaw_twist(quat_mul(ref, quat_inv(start_quat))) + goal_turn),
        "turned": yaw_twist(quat_mul(now, quat_inv(start_quat))),
      }
      end = {k: torch.where(valid, state[k], v) for k, v in end.items()}
      if gate is not None:  # a world that just ended keeps its counters until its next observe()
        ended = active & ~valid
        for k in GATE_STATS:
          stats[k] = torch.where(ended, inputs.gate_state.stats[k], stats[k])
      active &= valid
    student.train(was_training)
    fields = _goal_fields({k: v.cpu().numpy() for k, v in end.items()})
    if gate is None:
      row = self._report(rec, diverged.cpu().numpy(), wandb, fields)
      row = _rename(row | {f"Eval/{k}": v for k, v in summarize_goal(self.last_clips).items()}, name)
      if hints == "proposer":
        row[f"Eval/{name}/all/proposer_hint_rate"] = float(given / decisions.clamp(min=1))
      return row
    for k in GATE_STATS:  # worlds still playing when the step budget ran out
      stats[k] = torch.where(active, inputs.gate_state.stats[k], stats[k])
    scored = torch.stack(rec["valid"]).sum(0).cpu().numpy()
    extra = _gate_fields({k: v.cpu().numpy() for k, v in stats.items()}, scored, self.clip_frames - self.start_frame)
    extra = [a | b for a, b in zip(extra, fields, strict=True)]
    row = self._report(rec, diverged.cpu().numpy(), wandb, extra)
    row |= {f"Eval/{k}": v for k, v in summarize_gate(self.last_clips).items()}
    row |= {f"Eval/{k}": v for k, v in summarize_goal(self.last_clips).items()}
    return _rename(row, name)

  @staticmethod
  def _diagnostics() -> tuple[str, ...]:
    from supermimic.hoi.evaluate import DIAGNOSTICS

    return DIAGNOSTICS


def _wrap(angle: torch.Tensor) -> torch.Tensor:
  return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def _goal_fields(end: dict[str, np.ndarray]) -> list[dict]:
  """Per clip, from the last scored frame: the object's distance to the goal, its remaining
  turn about the vertical, and the turns asked and made since the start (degrees)."""
  return [
    {
      "goal_pos_err_m": float(end["pos_err"][c]), "goal_yaw_err_deg": float(np.degrees(abs(end["yaw_err"][c]))),
      "goal_asked_deg": float(np.degrees(end["asked"][c])), "goal_turned_deg": float(np.degrees(end["turned"][c])),
    }
    for c in range(len(end["pos_err"]))
  ]  # fmt: skip


def summarize_goal(clips: list[dict]) -> dict[str, float]:
  """``<group>/goal_*`` over the scored clips (module doc; groups as ``summarize``). A clip
  that diverged at once has no last frame: it misses its goal and stays out of the means."""
  groups: dict[str, list[dict]] = {"all": clips}
  for c in clips:
    groups.setdefault(c["type"], []).append(c)
    groups.setdefault(c["kind"], []).append(c)
  out: dict[str, float] = {}
  for g, all_cs in groups.items():
    cs = [c for c in all_cs if c["scored"]]
    if not cs:
      continue
    at = [c["goal_pos_err_m"] <= OBJECT_POS_FAIL_M and not c["fell"] for c in cs]
    out[f"{g}/goal_position_rate"] = float(np.mean(at))
    out[f"{g}/goal_pose_rate"] = float(np.mean([a and c["goal_yaw_err_deg"] <= GOAL_YAW_DEG for a, c in zip(at, cs)]))
    ended = [c for c in cs if np.isfinite(c["goal_pos_err_m"])]
    if ended:
      out[f"{g}/goal_pos_err_m"] = float(np.mean([c["goal_pos_err_m"] for c in ended]))
      out[f"{g}/goal_yaw_err_deg"] = float(np.mean([c["goal_yaw_err_deg"] for c in ended]))
    turning = [c for c in ended if abs(c["goal_asked_deg"]) >= GOAL_YAW_DEG]
    if turning:
      made = sum(c["goal_turned_deg"] * np.sign(c["goal_asked_deg"]) for c in turning)
      out[f"{g}/goal_turn_ratio"] = float(made / sum(abs(c["goal_asked_deg"]) for c in turning))
  return out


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
    f", at the goal {row[f'{g}/goal_position_rate'] * clips:.0f}/{clips:.0f}, turned too "
    f"{row[f'{g}/goal_pose_rate'] * clips:.0f}/{clips:.0f}, yaw err {row.get(f'{g}/goal_yaw_err_deg', np.nan):.0f} deg, "
    f"turn ratio {row.get(f'{g}/goal_turn_ratio', np.nan):.2f}"
    if f"{g}/goal_position_rate" in row
    else ""
  ) + (
    f", gate: completed {row[f'{g}/gate/completed_rate'] * clips:.0f}/{clips:.0f}, clean "
    f"{row[f'{g}/gate/clean_rate'] * clips:.0f}/{clips:.0f}, keyframes reached {row[f'{g}/gate/keyframe_reach_rate']:.2f} "
    f"(first {row[f'{g}/gate/keyframe_first_rate']:.2f}), holds {row[f'{g}/gate/holds_per_clip']:.1f}/clip, "
    f"time x{row[f'{g}/gate/time_ratio']:.2f}"
    if f"{g}/gate/completed_rate" in row
    else ""
  )
