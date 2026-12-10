"""Object start offset (supermimic.hoi.command) and the pure helpers of tools/hoi/eval_object_perturb.py."""

import math
import sys
from pathlib import Path

import numpy as np
import torch

from supermimic.hoi.command import offset_object_start

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import eval_object_perturb as P  # noqa: E402


def test_offset_object_start_moves_radially_and_to_the_left():
  pos = torch.tensor([[1.0, 0.0, 0.4], [2.0, 3.0, 0.2]])
  root = torch.tensor([[0.0, 0.0, 0.8], [2.0, 1.0, 0.8]])  # object 1 is ahead in +y of its pelvis
  quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4)
  out, q = offset_object_start(pos, quat, root, (0.1, 0.0, 0.0))
  assert torch.allclose(out, torch.tensor([[1.1, 0.0, 0.4], [2.0, 3.1, 0.2]]))
  assert torch.equal(q, quat)
  out, _ = offset_object_start(pos, quat, root, (0.0, 0.2, 0.0))  # left of +x is +y, left of +y is -x
  assert torch.allclose(out, torch.tensor([[1.0, 0.2, 0.4], [1.8, 3.0, 0.2]]))
  out, _ = offset_object_start(pos, quat, root, (-0.1, -0.2, 0.0))
  assert torch.allclose(out, torch.tensor([[0.9, -0.2, 0.4], [2.2, 2.9, 0.2]]))
  assert torch.equal(pos, torch.tensor([[1.0, 0.0, 0.4], [2.0, 3.0, 0.2]]))  # the input is not changed


def test_offset_object_start_turns_about_the_vertical():
  pos = torch.tensor([[1.0, 0.0, 0.4]])
  half = math.radians(30.0) / 2
  tilted = torch.tensor([[math.cos(half), math.sin(half), 0.0, 0.0]])  # 30 degrees about x
  out, q = offset_object_start(pos, tilted, torch.zeros(1, 3), (0.0, 0.0, 90.0))
  assert torch.equal(out, pos)
  z90 = torch.tensor([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)])
  w1, x1, y1, z1 = z90
  w2, x2, y2, z2 = tilted[0]
  expected = torch.stack([
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ])  # fmt: skip
  assert torch.allclose(q[0], expected, atol=1e-6)


def test_offset_object_start_leaves_an_object_above_the_pelvis_in_place():
  pos = torch.tensor([[0.5, 0.5, 1.0]])
  out, _ = offset_object_start(pos, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([[0.5, 0.5, 0.8]]), (0.2, 0.2, 0))
  assert torch.allclose(out, pos)


def test_conditions_names_and_order():
  c = P.conditions(["base", "offset", "yaw", "mass"], [0.1, 0.2], ["away", "left"], [15], [2], 2, 1)
  assert [x.name for x in c] == [
    "base", "base", "away_0.1", "left_0.1", "away_0.2", "left_0.2", "yaw_+15", "yaw_-15", "mass_2",
  ]  # fmt: skip
  assert [x.rep for x in c[:2]] == [0, 1]
  assert c[3].offset == (0.0, 0.1, 0.0) and c[4].offset == (0.2, 0.0, 0.0)
  assert c[7].offset == (0.0, 0.0, -15.0) and c[8].mass == 2.0
  assert [x.name for x in P.conditions(["mass"], [], [], [], [0.5], 3, 2)] == ["mass_0.5", "mass_0.5"]


def test_clip_extras():
  t = 6
  ref = np.zeros((t, 3))
  ref[:, 0] = np.linspace(0.0, 1.0, t)  # the reference carries the object 1 m along x
  obj = ref + np.array([0.0, 0.3, 0.0])  # the robot does it 0.3 m to the side
  valid = np.ones(t, dtype=bool)
  valid[-1] = False  # the last step is not scored
  contact = np.zeros((t, 2), dtype=int)
  contact[2:, 0] = 1
  contact[3:, 1] = 1
  contact[1, 1] = -1  # unknown labels do not count
  gap = np.full((t, 2), 0.1)
  gap[2:, 0] = 0.01
  out = P.clip_extras(obj, ref, gap, contact, valid)
  assert math.isclose(out["goal_err_m"], 0.3) and math.isclose(out["start_off_m"], 0.3)
  assert math.isclose(out["rel_err_m"], 0.0, abs_tol=1e-12)
  # Scored contact frames: left 2,3,4 (all reached), right 3,4 (none).
  assert out["reach_frames"] == 5 and math.isclose(out["reach"], 3 / 5)
  assert P.clip_extras(obj, ref, gap, contact, np.zeros(t, dtype=bool)) == {k: None for k in P.EXTRA_KEYS}
  out = P.clip_extras(obj, ref, gap, np.zeros((t, 2), dtype=int), valid)
  assert out["reach"] is None and out["reach_frames"] == 0


def _row(cond, policy, rep, both, goal, pen, scored=None):
  n = len(both)
  return {
    "cond": cond, "policy": policy, "rep": rep, "clip": [f"c{i}" for i in range(n)], "type": ["box"] * n,
    "kind": ["hand"] * n, "scored": scored or [True] * n, "both": both, "both_position": both, "phc": [True] * n,
    "fell": [False] * n, "goal_err_m": goal, "rel_err_m": goal, "reach": [1.0] * n, "reach_frames": [10] * n,
    "start_pen_m": pen,
  }  # fmt: skip


def test_summarize_rows_leaves_out_blocked_and_unscored_clips_and_pools_directions():
  rows = [
    _row("base", "dense", 0, [True, False, True], [0.1, 0.5, 0.1], [0.0, 0.0, 0.0]),
    _row("base", "dense", 1, [True, True, True], [0.1, 0.1, 0.1], [0.0, 0.0, 0.0]),
    _row("away_0.1", "dense", 0, [True, False, False], [0.1, 0.5, 0.5], [0.0, 0.05, 0.0]),
    _row("left_0.1", "dense", 0, [True, True, False], [0.1, 0.1, 0.5], [0.0, 0.0, 0.0], [True, True, False]),
  ]
  s = {x["cond"]: x for x in P.summarize_rows(rows)}
  assert s["base"]["runs"] == 2 and s["base"]["clips"] == 3 and math.isclose(s["base"]["joint"], 5 / 6)
  assert s["away_0.1"]["blocked"] == 1 and s["away_0.1"]["clips"] == 2 and s["away_0.1"]["joint"] == 0.5
  assert s["left_0.1"]["clips"] == 2 and s["left_0.1"]["blocked"] == 0 and s["left_0.1"]["goal"] == 1.0
  pooled = s["0.1 pooled"]
  assert pooled["runs"] == 2 and pooled["clips"] == 2 and math.isclose(pooled["joint"], 3 / 4)
  assert math.isclose(pooled["goal"], 3 / 4) and pooled["reach"] == 1.0
  by = P.summarize_rows(rows, by="type")
  assert {x["part"] for x in by} == {"box"}
  assert sorted(P._cond_order(x) for x in ("mass_2", "base", "0.1 pooled", "away_0.1", "yaw_+15"))[0] == (0, 0.0, "")
