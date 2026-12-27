"""Motion command of the locomotion teacher: mjlab's, plus one world per clip for evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def clip_starts(motion_ends: torch.Tensor) -> torch.Tensor:
  """The first frame of every clip."""
  return torch.cat([torch.zeros_like(motion_ends[:1]), motion_ends[:-1]])


class LocoMotionCommand(MotionCommand):
  cfg: LocoMotionCommandCfg

  def _uniform_sampling(self, env_ids: torch.Tensor) -> torch.Tensor:
    if self.cfg.eval_clips:  # world i plays clip i from its first frame
      return clip_starts(self.motion.motion_ends)[env_ids]
    return super()._uniform_sampling(env_ids)


@dataclass(kw_only=True)
class LocoMotionCommandCfg(MotionCommandCfg):
  eval_clips: bool = False
  """Evaluation: world i plays clip i from its first frame (one world per clip;
  sampling_mode 'uniform')."""

  def build(self, env: ManagerBasedRlEnv) -> LocoMotionCommand:
    return LocoMotionCommand(self, env)
