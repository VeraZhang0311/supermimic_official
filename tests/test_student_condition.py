"""Geometry of the student's inputs, the object shape points and the planner's keyframe gate."""

from __future__ import annotations

import math

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from tensordict import TensorDict

from supermimic.student import model as M
from supermimic.student.condition import (
  MODES,
  OBJECT,
  SHAPE_GROUP,
  VARIANT,
  GateState,
  StudentInputsCfg,
  compact,
  expand,
  heading_inverse,
  mode_probabilities,
  pose9,
  rewind_target,
  root_payload,
  rot6,
  trained_modes,
)
from supermimic.student.shape import (
  farthest_point_sample,
  shape_point_sets,
  union_surface_points,
)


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


def test_outer_surface_has_no_seams_between_hulls(tmp_path):
  # Two cubes that share a face: it is inside the object, and the plain sampler keeps it.
  a, b = tmp_path / "a.obj", tmp_path / "b.obj"
  _write_cube(a, (0.0, 0.0, 0.0), 0.5)
  _write_cube(b, (1.0, 0.0, 0.0), 0.5)
  files = [str(a), str(b)]
  on_seam = lambda p: (np.abs(p[:, 0] - 0.5) < 1e-6) & (np.abs(p[:, 1:3]) < 0.49).all(1)  # noqa: E731
  plain, outer = union_surface_points(files, samples=6000), union_surface_points(files, samples=6000, outer=True)
  assert on_seam(plain).mean() > 0.1 and not on_seam(outer).any()
  assert len(outer) > 0.99 * (~on_seam(plain)).sum()  # nothing else goes
  with_normals = union_surface_points(files, samples=6000, normals=True, outer=True)
  np.testing.assert_array_equal(with_normals[:, :3], outer)


def test_gate_holds_a_missed_keyframe_until_its_holds_run_out():
  g = GateState(3, max_holds=2, device="cpu")
  ids = torch.tensor([0, 1, 2])
  no = torch.tensor([False, False, False])
  # World 0 reaches its keyframe at once, world 1 on its second try, world 2 never.
  assert g.update(ids, torch.tensor([True, False, False]), no).tolist() == [False, True, True]
  assert g.update(ids[1:], torch.tensor([True, False]), no[1:]).tolist() == [False, True]
  assert g.update(ids[2:], torch.tensor([False]), no[2:]).tolist() == [False]  # out of holds: moves on
  s = {k: v.tolist() for k, v in g.stats.items()}
  assert s["checked"] == [1, 1, 1] and s["reached"] == [1, 1, 0] and s["first"] == [1, 0, 0]
  assert s["holds"] == [0, 1, 2] and g.tries.tolist() == [0, 0, 0]
  # The final keyframe: reached completes the clip; missed without holds only settles it.
  final = torch.tensor([True, True, True])
  g.update(ids, torch.tensor([True, False, False]), final)
  assert g.stats["completed"].tolist() == [1, 0, 0] and g.stats["final_seen"].tolist() == [1, 0, 0]
  g.reset(torch.tensor([0]))
  assert all(int(v[0]) == 0 for v in g.stats.values())


def test_gate_with_no_holds_only_measures():
  g = GateState(2, max_holds=0, device="cpu")
  hold = g.update(torch.tensor([0, 1]), torch.tensor([True, False]), torch.tensor([False, True]))
  assert hold.tolist() == [False, False]
  assert g.stats["checked"].tolist() == [1, 1] and g.stats["final_seen"].tolist() == [0, 1]
  assert g.stats["completed"].tolist() == [0, 0]


def test_rewind_stops_at_the_newest_past_keyframe_or_the_start():
  deadline = torch.tensor([200, 200, 200])
  past = torch.tensor([120, 180, 0])
  valid = torch.tensor([True, True, False])
  start = torch.tensor([100, 100, 170])
  assert rewind_target(deadline, past, valid, start, 50).tolist() == [150, 180, 170]


def test_gate_fields_and_summary():
  from supermimic.student.evaluate import _gate_fields, summarize_gate

  stats = {
    "checked": np.array([4, 5]), "first": np.array([4, 2]), "reached": np.array([4, 4]),
    "holds": np.array([0, 3]), "final_seen": np.array([1, 1]), "completed": np.array([1, 1]),
  }  # fmt: skip
  fields = _gate_fields(stats, scored_frames=np.array([99, 300]), frames=np.array([100, 200]))
  assert [f["gate_clean"] for f in fields] == [True, False]  # clip 1 gave up on one keyframe
  assert fields[0]["gate_time_ratio"] == 1.0 and fields[1]["gate_time_ratio"] == 300 / 199
  clips = [{"type": "box", "kind": "hand", "scored": True, **f} for f in fields]
  out = summarize_gate(clips + [{"type": "box", "kind": "hand", "scored": False}])
  assert out["all/gate/completed_rate"] == 1.0 and out["all/gate/clean_rate"] == 0.5
  assert out["box/gate/keyframe_reach_rate"] == 8 / 9 and out["hand/gate/keyframe_first_rate"] == 6 / 9
  assert out["all/gate/holds_per_clip"] == 1.5


def test_point_sets_start_with_the_deterministic_fps(tmp_path):
  a, b = tmp_path / "a.obj", tmp_path / "b.obj"
  _write_cube(a, (0.0, 0.0, 0.0), 0.5)
  _write_cube(b, (0.5, 0.0, 0.0), 0.5)
  files = [str(a), str(b)]
  sets = shape_point_sets(files, 32, groups=4)
  assert sets.shape == (4, 32, 3)
  torch.testing.assert_close(sets[0], farthest_point_sample(torch.from_numpy(union_surface_points(files)), 32))
  torch.testing.assert_close(sets, shape_point_sets(files, 32, groups=4))  # reproducible
  for g in range(1, 4):
    assert not torch.allclose(sets[g], sets[0])
  pts = torch.from_numpy(union_surface_points(files))
  assert not torch.equal(farthest_point_sample(pts, 32, start=7), farthest_point_sample(pts, 32))


def test_mode_probabilities_cover_every_mode():
  assert MODES[OBJECT] == "object"
  assert mode_probabilities(StudentInputsCfg()) == (0.0, 0.2, 0.0, 0.8)  # the depth student's mix
  assert trained_modes(StudentInputsCfg()) == [1, 3]
  # A saved three-mode config (the 27k student) reads as object 0.
  assert mode_probabilities(StudentInputsCfg(mode_probabilities=(0.4, 0.2, 0.4))) == (0.4, 0.2, 0.4, 0.0)
  for bad in ((0.5, -0.1, 0.6, 0.0), (0.0, 0.0, 0.0, 0.0), (0.2,) * 5):
    try:
      mode_probabilities(StudentInputsCfg(mode_probabilities=bad))
    except ValueError:
      continue
    raise AssertionError(bad)


def test_replay_keeps_the_point_set_and_redraws_its_noise():
  b, k, nb, cand = 5, 7, 33, torch.tensor([30, 31, 32, 4, 5])
  bank = torch.randn(3, 4, 16, 3)  # variants, groups, points
  td = TensorDict(
    {M.CART: torch.randn(b, k, nb, 12), M.CART_MASK: torch.zeros(b, k, nb, 3), M.SHAPE: torch.zeros(b, 16, 3),
     M.MODE: torch.zeros(b, dtype=torch.long)},
    batch_size=[b],
  )  # fmt: skip
  variant, group = torch.tensor([0, 1, 2, 1, 0]), torch.tensor([3, 0, 1, 2, 3])
  stored = compact(td, cand, variant, group)
  assert M.SHAPE not in stored.keys() and torch.equal(stored[SHAPE_GROUP], group)
  clean = expand(stored, cand, nb, bank)
  assert torch.equal(clean[M.SHAPE], bank[variant, group]) and VARIANT not in clean.keys()
  assert torch.equal(clean[M.CART][:, :, cand], td[M.CART][:, :, cand])
  noisy = expand(stored, cand, nb, bank, shape_noise=0.005, generator=torch.Generator().manual_seed(0))
  diff = noisy[M.SHAPE] - bank[variant, group]
  assert 0 < float(diff.abs().max()) <= 0.005
  # One point set per variant (the 27k student's) still works, as set 0.
  assert torch.equal(expand(compact(td, cand, variant), cand, nb, bank[:, 0])[M.SHAPE], bank[variant, 0])
