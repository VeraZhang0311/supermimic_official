"""The object goal as a point cloud: "these points should end up here" (depth students).

Decided 2026-12-27: no yaw tracker at deployment. When the upper system issues an object
goal it takes a snapshot of the object points the camera sees at that moment and moves
them rigidly to where they should end up; both stay fixed in the odometry frame until the
next goal. The policy sees the goal points, where each of them was in the snapshot, the
time left, and the current camera frames, and works out itself what is left to do.

  with an orientation     the snapshot moved by the rigid motion that takes the object
                          from its pose in the snapshot's frame to the goal pose
  without an orientation  the snapshot collapsed to its centroid, moved by the
                          displacement of the object's centre: a point goal is the same
                          input with every point in one place
  nothing seen yet        (training resets in the middle of a clip only) the object's
                          centre, collapsed as above, until the first camera frame comes

In simulation the rigid motion comes from the true pose at the frame's capture and the
reference pose of the goal; the upper system's error is a shift and a turn about the
vertical through the object's goal centre, drawn per goal by the caller.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_inv, quat_mul


def turn_about_z(angle: torch.Tensor) -> torch.Tensor:
  """Quaternions (..., 4 wxyz) of turns ``angle`` (...) about the vertical."""
  axis = angle.new_tensor((0.0, 0.0, 1.0)).expand(*angle.shape, 3)
  return quat_from_angle_axis(angle, axis)


class GoalClouds:
  """The snapshot behind every world's current goal. Positions are in any frame fixed to
  the world that the caller also gives the goal poses in (env-local here)."""

  def __init__(self, num_envs: int, points: int, device: torch.device | str):
    n, q = num_envs, points
    self.points = torch.zeros(n, q, 3, device=device)
    self.valid = torch.ones(n, q, dtype=torch.bool, device=device)
    self.pos = torch.zeros(n, 3, device=device)  # the object's pose in the snapshot
    self.quat = torch.zeros(n, 4, device=device)
    self.quat[:, 0] = 1.0
    self.seen = torch.zeros(n, dtype=torch.bool, device=device)
    """The goal comes from a camera frame (False: from the object's centre)."""
    self.oriented = torch.ones(n, dtype=torch.bool, device=device)
    self.shift = torch.zeros(n, 3, device=device)
    self.turn = torch.zeros(n, device=device)

  def issue(
    self, ids: torch.Tensor, points: torch.Tensor, valid: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor,
    now_pos: torch.Tensor, now_quat: torch.Tensor, centre: torch.Tensor,
  ) -> None:
    """New snapshots for worlds ``ids`` (M): ``points`` (M, Q, 3) with ``valid`` (M, Q), the
    object's pose ``pos``, ``quat`` when they were seen and ``now_pos``, ``now_quat`` its
    current one; ``centre`` (M, 3) is the object's centre in its own frame. A world
    without a valid point takes its current centre."""
    seen = valid.any(-1)
    pos = torch.where(seen[:, None], pos, now_pos)
    quat = torch.where(seen[:, None], quat, now_quat)
    w = valid.float().unsqueeze(-1)
    centroid = (points * w).sum(1) / w.sum(1).clamp_min(1.0)
    at = torch.where(seen[:, None], centroid, pos + quat_apply(quat, centre))
    one = ~(seen & self.oriented[ids])  # collapsed to a single place
    self.points[ids] = torch.where(one[:, None, None], at[:, None], points * w)
    self.valid[ids] = valid | one[:, None]
    self.pos[ids], self.quat[ids], self.seen[ids] = pos, quat, seen

  def place(self, goal_pos: torch.Tensor, goal_quat: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """The goal points (N, G, Q, 3) for object goal poses (N, G, 3), (N, G, 4)."""
    n, g, _ = goal_pos.shape
    q = self.points.shape[1]
    c = centre[:, None].expand(n, g, 3)
    goal_centre = goal_pos + quat_apply(goal_quat, c) + self.shift[:, None]
    from_centre = self.points - (self.pos + quat_apply(self.quat, centre))[:, None]
    motion = quat_mul(goal_quat, quat_inv(self.quat)[:, None].expand(n, g, 4).contiguous())
    motion = quat_mul(turn_about_z(self.turn)[:, None].expand(n, g, 4).contiguous(), motion)
    still = torch.zeros_like(motion)
    still[..., 0] = 1.0
    motion = torch.where(self.oriented[:, None, None], motion, still)
    rel = quat_apply(
      motion[:, :, None].expand(n, g, q, 4).contiguous(), from_centre[:, None].expand(n, g, q, 3).contiguous()
    )
    return goal_centre[:, :, None] + rel
