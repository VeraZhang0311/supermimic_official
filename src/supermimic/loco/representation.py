"""GenCoord representation of the locomotion teacher."""

from __future__ import annotations

import torch

from supermimic.loco.env_cfg import DRIFT_LIMIT
from supermimic.representations import GenCoordRepresentation


class LocoGenCoordRepresentation(GenCoordRepresentation):
  """GenCoord whose actor sees the whole goal, reference position included, and whose
  imagined episodes also end when the root drifts ``DRIFT_LIMIT`` from the reference
  (``bad_anchor_drift`` in the simulator). The base actor sees the reference's
  orientation only, so it could not walk back to where the reference is."""

  FULL_ACTOR_GOAL = True

  def compute_wm_goal(self, motion, motion_times, aux_state):
    goal, _ = super().compute_wm_goal(motion, motion_times, aux_state)
    return goal, goal

  def extra_termination_errors(self, aux_state, ref_anchor_pos_w, ref_anchor_quat_w, motion_times):
    del ref_anchor_quat_w, motion_times
    drift = torch.linalg.vector_norm(aux_state[..., :2] - ref_anchor_pos_w[..., :2], dim=-1, keepdim=True)
    return drift / DRIFT_LIMIT
