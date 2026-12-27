"""Environment of the locomotion teacher: the GenCoord G1 tracking task on the HOI robot."""

from __future__ import annotations

import os
from dataclasses import fields
from typing import cast

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from supermimic.hoi import mdp
from supermimic.hoi.env_cfg import configure_hoi_physics, use_hoi_robot
from supermimic.loco.command import LocoMotionCommand, LocoMotionCommandCfg

DRIFT_LIMIT = 0.5
"""Horizontal distance (m) of the pelvis from the reference that ends an episode. The
base task ends episodes on height and tilt only, so a robot that walks beside its
reference would go on; the student learns to reach waypoints from this teacher."""
EVAL_SEED = 42
KEEP_TERMINATIONS = ("time_out", "motion_end", "nonfinite_state")


def bad_anchor_drift(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
  cmd = cast(LocoMotionCommand, env.command_manager.get_term(command_name))
  return (cmd.anchor_pos_w - cmd.robot_anchor_pos_w)[:, :2].norm(dim=-1) > threshold


def loco_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  # Imported here: supermimic.tasks registers this task (see hoi_env_cfg).
  from supermimic.tasks.env_cfgs import gencoord_env_cfg

  cfg = gencoord_env_cfg(play=play)
  use_hoi_robot(cfg)
  base = cfg.commands["motion"]
  cfg.commands["motion"] = LocoMotionCommandCfg(**{f.name: getattr(base, f.name) for f in fields(base)})
  cfg.events["quiet_linesearch_warnings"] = EventTermCfg(mode="startup", func=mdp.quiet_linesearch_warnings)
  cfg.terminations["anchor_drift"] = TerminationTermCfg(
    func=bad_anchor_drift, params={"command_name": "motion", "threshold": DRIFT_LIMIT}
  )
  cfg.terminations["nonfinite_state"] = TerminationTermCfg(
    func=mdp.nonfinite_state, params={"entity_name": None}
  )
  return cfg


def loco_eval_env_cfg(
  library: str, physics: str = "mjlab", action_contract: str | None = None
) -> ManagerBasedRlEnvCfg:
  """One world per clip of ``library`` from its first frame: nominal ``physics``, no
  randomization, no reset noise and no early termination, as the HOI evaluation."""
  cfg = loco_env_cfg(play=True)
  configure_hoi_physics(cfg, physics, nominal=True, action_contract=action_contract)
  cmd = cfg.commands["motion"]
  cmd.motion_file = os.path.expanduser(library)
  cmd.eval_clips, cmd.sampling_mode = True, "uniform"
  cmd.pose_range, cmd.velocity_range, cmd.joint_position_range = {}, {}, (0.0, 0.0)
  for name in ("foot_friction", "base_com", "encoder_bias", "push_robot"):
    cfg.events.pop(name, None)
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in KEEP_TERMINATIONS}
  cfg.seed = EVAL_SEED
  return cfg


def is_loco_env(cfg: ManagerBasedRlEnvCfg) -> bool:
  return isinstance(cfg.commands.get("motion"), LocoMotionCommandCfg)
