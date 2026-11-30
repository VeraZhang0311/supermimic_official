"""Geometry of the student's inputs and the object shape points."""

from __future__ import annotations

import math

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from supermimic.student.condition import heading_inverse, pose9, root_payload, rot6
from supermimic.student.shape import farthest_point_sample, union_surface_points


def yaw(angle: float, n: int = 1) -> torch.Tensor:
  z = torch.zeros(n)
  return quat_from_euler_xyz(z, z, torch.full((n,), angle))


def test_rot6_is_the_rotated_x_and_z_axes():
  identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  torch.testing.assert_close(rot6(identity), torch.tensor([[1.0, 0, 0, 0, 0, 1]]))
  torch.testing.assert_close(rot6(yaw(math.pi / 2)), torch.tensor([[0.0, 1, 0, 0, 0, 1]]), atol=1e-6, rtol=0)


def test_poses_are_in_the_current_torso_heading_frame():
  # Torso at (1, 2, 1) facing +y, pitched forward: only its heading counts.
  torso = quat_from_euler_xyz(torch.zeros(1), torch.tensor([0.3]), torch.tensor([math.pi / 2]))
  hinv = heading_inverse(torso)
  origin = torch.tensor([[1.0, 2.0, 1.0]])
  # An object 0.5 m in front (+y world) and 0.2 m lower, also facing +y.
  out = pose9(hinv, origin, torch.tensor([[1.0, 2.5, 0.8]]), yaw(math.pi / 2))
  torch.testing.assert_close(out[0, :3], torch.tensor([0.5, 0.0, -0.2]), atol=1e-6, rtol=0)
  torch.testing.assert_close(out[0, 3:], torch.tensor([1.0, 0, 0, 0, 0, 1]), atol=1e-6, rtol=0)
  # A pelvis keyframe 1 m to the torso's left, turned a further 30 degrees.
  root = root_payload(hinv, origin, torch.tensor([[0.0, 2.0, 0.8]]), yaw(math.pi / 2 + math.pi / 6))
  torch.testing.assert_close(
    root[0], torch.tensor([0.0, 1.0, math.sin(math.pi / 6), math.cos(math.pi / 6)]), atol=1e-6, rtol=0
  )


def test_payload_functions_take_extra_leading_dims():
  hinv = heading_inverse(yaw(0.4, 3))
  origin = torch.randn(3, 3)
  pos, quat = torch.randn(3, 5, 7, 3), yaw(0.1, 105).view(3, 5, 7, 4)
  assert pose9(hinv, origin, pos, quat).shape == (3, 5, 7, 9)
  # A non-contiguous slice, as the planner's past keyframes take it.
  assert root_payload(hinv, origin, pos[:, :3, 0], quat[:, :3, 0]).shape == (3, 3, 4)


def _write_cube(path, centre, half):
  c, h = np.asarray(centre), half
  verts = [c + h * np.array([x, y, z]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
  quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
  lines = [f"v {v[0]} {v[1]} {v[2]}" for v in verts]
  for a, b, cc, d in quads:
    lines += [f"f {a + 1} {b + 1} {cc + 1}", f"f {a + 1} {cc + 1} {d + 1}"]
  path.write_text("\n".join(lines) + "\n")


def test_union_surface_drops_points_inside_other_hulls(tmp_path):
  a, b = tmp_path / "a.obj", tmp_path / "b.obj"
  _write_cube(a, (0.0, 0.0, 0.0), 0.5)
  _write_cube(b, (0.5, 0.0, 0.0), 0.5)
  pts = union_surface_points([str(a), str(b)], samples=5000)
  inside_a = (np.abs(pts) < 0.5 - 1e-3).all(1)
  inside_b = (np.abs(pts - [0.5, 0.0, 0.0]) < 0.5 - 1e-3).all(1)
  assert not (inside_a | inside_b).any()
  assert len(pts) > 3000  # a quarter of the area lies inside the other cube
  fps = farthest_point_sample(torch.from_numpy(pts), 32)
  assert fps.shape == (32, 3) and torch.equal(fps, farthest_point_sample(torch.from_numpy(pts), 32))
