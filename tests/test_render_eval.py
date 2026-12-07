"""tools/hoi/render_eval.py: simplifying the robot's STL meshes for slow GPUs;
render_student.py: choosing the clips to render."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import render_eval  # noqa: E402
import render_student  # noqa: E402

TRI = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def stl(triangles: np.ndarray) -> bytes:
  rows = np.zeros(len(triangles), TRI)
  rows["v"] = triangles
  return b"solid test".ljust(80, b" ") + np.uint32(len(rows)).tobytes() + rows.tobytes()


def read(raw: bytes) -> np.ndarray:
  return np.frombuffer(raw[84:], TRI)["v"]


def test_decimate_merges_close_vertices_and_drops_collapsed_triangles():
  big = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
  sliver = np.array([[0.5, 0.5, 0], [0.5004, 0.5, 0], [0.5, 0.5003, 0]], np.float32)  # inside one 1 cm cell
  out = read(render_eval._decimate_stl(stl(np.stack([big, sliver, big])), 0.01))
  assert len(out) == 1  # the sliver collapsed, the duplicate is gone
  assert np.abs(out[0] - big).max() < 0.01
  n = np.frombuffer(render_eval._decimate_stl(stl(big[None]), 0.01)[84:], TRI)["n"][0]
  np.testing.assert_allclose(n, [0, 0, 1], atol=1e-6)


def test_decimate_keeps_ascii_stl():
  raw = b"solid ascii\nendsolid ascii\n"
  assert render_eval._decimate_stl(raw, 0.01) == raw


def test_choose_across_prefers_clips_passing_in_more_modes():
  def clip(t, pose, pos=None, scored=True):
    return {"type": t, "scored": scored, "body_and_object_pose_pass": pose,
            "body_and_object_position_pass": pose if pos is None else pos}  # fmt: skip

  clips = {
    "dense": [clip("a", False), clip("a", True), clip("a", False, True), clip("a", True, scored=False), clip("b", False)],
    "vr3pt": [clip("a", False), clip("a", True), clip("a", False, True), clip("a", True), clip("b", False)],
  }
  # a: clip 1 passes in both modes, clip 2 only with the object's position, clip 0 never;
  # clip 3 is unscored in dense. b has only a failing clip, which still fills its slot.
  assert render_student.choose_across(clips, 2, seed=0) == [1, 2, 4]
  assert render_student.modes_passed(clips, 2) == (0, 2)
  # One fail per object: the best clip, then the one passing in the fewest modes (clip 0),
  # never a clip twice (b's only clip is its best).
  assert render_student.choose_across(clips, 2, seed=0, fails=1) == [1, 0, 4]
