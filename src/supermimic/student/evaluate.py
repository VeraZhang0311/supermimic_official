"""Protected evaluation of the student, per input mode, scored like the teacher.

``HoiEvaluator`` (``supermimic.hoi.evaluate``) builds the eval env (one world per
held-out clip, nominal physics, first allowed start frame, no early terminations,
seed 42) and scores every clip; here the student plays it in one forced mode with
clean inputs (no sensor noise), every planner part visible with its rotation and
zero flow init noise, as ProtoMotions' keyframe evaluation does. The planner
deadlines follow the training rule from a fixed seed. The same evaluator plays the
teacher (``run_teacher``) to check the harness against its repeat evaluations.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

from supermimic.hoi.evaluate import EVAL_SEED, HoiEvaluator
from supermimic.student.condition import MODES, StudentInputs, StudentInputsCfg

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
  def run_student(self, student: FlowStudent, mode: int) -> dict:
    """Play every clip once in ``mode`` (0 dense, 1 vr3pt, 2 planner)."""
    import wandb

    env, raw = self.env, self.env.unwrapped
    robot, obj = raw.scene["robot"], self.cmd.object
    tm = raw.termination_manager
    was_training = student.training
    student.eval()
    inputs = StudentInputs(
      raw, self.inputs_cfg, student.cfg, self.shape_points, seed=EVAL_SEED + mode, forced_mode=mode, all_visible=True
    )
    self.inputs = inputs  # read by recording subclasses (tools/hoi/render_student.py)
    env.reset()
    n = env.num_envs
    active = torch.ones(n, dtype=torch.bool, device=raw.device)
    diverged = torch.zeros_like(active)
    rec = {k: [] for k in (*self._diagnostics(), "pelvis_drop_m", "ref_time_s", "valid")}
    origins = raw.scene.env_origins
    for _ in range(self.max_steps):
      if not bool(active.any()):
        break
      action = student.act(inputs.observe())
      _, _, dones, _ = env.step(action)
      finite = torch.isfinite(robot.data.root_link_pos_w).all(-1) & torch.isfinite(obj.data.root_link_pos_w).all(-1)
      if "nonfinite_state" in tm.active_terms:
        finite &= ~tm.get_term("nonfinite_state").bool()
      diverged |= active & ~finite
      valid = active & ~dones.bool() & finite
      self._record(rec, valid, robot, obj, origins)
      active &= valid
    student.train(was_training)
    return _rename(self._report(rec, diverged.cpu().numpy(), wandb), MODES[mode])

  @staticmethod
  def _diagnostics() -> tuple[str, ...]:
    from supermimic.hoi.evaluate import DIAGNOSTICS

    return DIAGNOSTICS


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
  )
