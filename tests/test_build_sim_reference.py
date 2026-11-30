"""tools/hoi/build_sim_reference.py: a reference library from a teacher's recorded rollouts."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import build_sim_reference as B  # noqa: E402

JOINTS = [f"j{i}" for i in range(29)]
# name, split, source frames, start frame, decision, keep_from_s, keep_until_s
CLIPS = [
  ("ds:a", "train", 12, 0, "keep", "", ""),
  ("ds:b", "train", 10, 0, "drop", "", ""),
  ("ds:c#0", "eval", 14, 3, "keep", "", ""),
  ("ds:d", "train", 20, 0, "keep", "0.06", "0.3"),
]


def quat(n: int, k: float) -> np.ndarray:
  """wxyz, a rotation about z by k * frame radians."""
  ang = k * np.arange(n)
  return np.stack([np.cos(ang / 2), 0 * ang, 0 * ang, np.sin(ang / 2)], 1)


def rollout_states(c: int, n_src: int, s0: int) -> dict:
  """A clip's 'simulated' states: qpos row k encodes (clip, source frame it is scored against)."""
  ref_frame = np.r_[s0, np.arange(s0 + 2, n_src)]
  m = len(ref_frame)
  q = np.zeros((m, 43))
  q[:, 0] = 100 * c + ref_frame  # root x identifies the frame
  q[:, 1:3] = 0.5
  q[:, 3:7] = quat(n_src, 0.01)[ref_frame]
  q[:, 7:36] = 0.001 * ref_frame[:, None] + np.arange(29) * 0.01
  q[:, 36] = 10 * c + 0.02 * ref_frame
  q[:, 39:43] = quat(n_src, 0.03)[ref_frame]
  v = {k: np.full((m, 3), float(c)) + ref_frame[:, None] for k in ("root_lin_vel", "root_ang_vel", "object_lin_vel", "object_ang_vel")}
  return dict(qpos=q.astype(np.float32), ref_frame=ref_frame.astype(np.int32), joint_vel=np.tile(ref_frame[:, None], 29).astype(np.float32),
              joint_names=np.asarray(JOINTS), scored=np.asarray(True), **{k: x.astype(np.float32) for k, x in v.items()})  # fmt: skip


def make(tmp: Path) -> tuple[Path, Path, Path]:
  lib, roll = tmp / "lib", tmp / "roll"
  (lib / "hoi" / "objects" / "box").mkdir(parents=True)
  (roll / "clips").mkdir(parents=True)
  (lib / "hoi" / "objects" / "box" / "hull.obj").write_text("v 0 0 0\n")
  lens = [c[2] for c in CLIPS]
  total = sum(lens)
  starts = np.r_[0, np.cumsum(lens)[:-1]]
  np.save(lib / "motion_ends.npy", np.cumsum(lens))
  np.save(lib / "hoi" / "clip_variant.npy", np.array([0, 1, 1, 0]))
  (lib / "motion_names.json").write_text(json.dumps([c[0] for c in CLIPS]))
  (lib / "joint_names.json").write_text(json.dumps(JOINTS))
  (lib / "hoi" / "clips.json").write_text(json.dumps([
    {"name": c[0].split(":")[1], "dataset": "ds", "span": [5, 5 + c[2]], "frames": c[2]} for c in CLIPS]))  # fmt: skip
  (lib / "hoi" / "variants.json").write_text(json.dumps({"object_types": ["box"], "variants": [
    {"name": "v0", "clips": 2, "frames": 1}, {"name": "v1", "clips": 2, "frames": 1}]}))  # fmt: skip
  hand = np.stack([np.arange(total) % 3 - 1, np.arange(total) % 2], 1).astype(np.int8)
  np.save(lib / "hoi" / "hand_contact.npy", hand)
  np.save(lib / "hoi" / "foot_contact.npy", -hand)
  np.save(lib / "hoi" / "ref_intersection.npy", np.arange(total) % 4 == 0)
  rows, table = [], []
  for c, (name, split, n, s0, dec, a, b) in enumerate(CLIPS):
    file = f"clips/{name.replace(':', '__')}.npz"
    np.savez(roll / file, **rollout_states(c, n, s0))
    rows.append({"name": name.split(":")[1], "dataset": "ds", "file": file})
    table.append({"clip": name, "split": split, "decision": dec, "keep_from_s": a, "keep_until_s": b,
                  "verdict": "pass" if c != 3 else "fail", "decided_by": "auto_pass" if c != 3 else "review",
                  "note": "cut" if a or b else ""})  # fmt: skip
  for path, rs in ((roll / "clips.csv", rows), (tmp / "table.csv", table)):
    with open(path, "w", newline="", encoding="utf-8") as fh:
      w = csv.DictWriter(fh, fieldnames=list(rs[0]))
      w.writeheader()
      w.writerows(rs)
  (roll / "eval.json").write_text(json.dumps({"run_dir": "r", "wandb_run": "w", "physics": "hw3"}))
  return lib, roll, tmp / "table.csv"


def test_place_maps_states_to_the_frames_they_were_scored_against():
  ref_frame = np.array([3, 5, 6, 7])
  v = np.array([[0.0], [2.0], [3.0], [4.0]])
  assert B.frame_map(ref_frame) == (3, 5)
  np.testing.assert_allclose(B.place(v, ref_frame)[:, 0], [0, 1, 2, 3, 4])
  q = quat(3, 0.4)
  mid = B.place(q[[0, 2]], np.array([0, 2]), quat=True)[1]
  np.testing.assert_allclose(mid, q[1], atol=1e-12)
  with pytest.raises(ValueError):
    B.frame_map(np.array([0, 1, 2]))


def test_keep_range_in_clip_time():
  assert B.keep_range(0, 99, "", "") == (0, 99)
  assert B.keep_range(0, 99, "0.8", "") == (40, 99)
  assert B.keep_range(0, 395, "", "5.0") == (0, 250)
  with pytest.raises(ValueError):
    B.keep_range(3, 50, "0.02", "")  # before the clip's start frame


def test_build(tmp_path, monkeypatch):
  lib, roll, table = make(tmp_path)
  out = tmp_path / "out"
  monkeypatch.setattr(sys, "argv", ["b", "--rollout", str(roll), "--lib", str(lib), "--table", str(table), "--out", str(out)])
  assert B.main() == 0
  names = json.loads((out / "motion_names.json").read_text())
  assert names == ["ds:a", "ds:c#0", "ds:d"]
  # a: frames 0..11; c: source frames 3..13 (start frame 3); d: 0.06..0.3 s -> frames 3..15
  ends = np.load(out / "motion_ends.npy")
  assert ends.tolist() == [12, 23, 36]
  src = {"ds:a": (0, 0, 11), "ds:c#0": (2, 3, 13), "ds:d": (3, 3, 15)}
  root = np.load(out / "root_pos_w.npy")
  jv = np.load(out / "joint_vel.npy")
  olv = np.load(out / "hoi" / "object_lin_vel_w.npy")
  hand = np.load(out / "hoi" / "hand_contact.npy")
  lib_hand = np.load(lib / "hoi" / "hand_contact.npy")
  lib_starts = np.r_[0, np.load(lib / "motion_ends.npy")[:-1]]
  starts = np.r_[0, ends[:-1]]
  for name, s in zip(names, starts, strict=True):
    c, a, b = src[name]
    frames = np.arange(a, b + 1)
    s0 = CLIPS[c][3]
    got = root[s : s + len(frames), 0]
    want = 100 * c + frames.astype(float)  # every frame is the state scored against it ...
    # ... and s0 + 1 is the mean of its neighbours, which here is the same number
    np.testing.assert_allclose(got, want, atol=1e-4)
    np.testing.assert_allclose(jv[s : s + len(frames), 0], frames, atol=1e-4)  # the simulator's velocities
    np.testing.assert_allclose(olv[s : s + len(frames), 0], c + frames, atol=1e-4)
    np.testing.assert_array_equal(hand[s : s + len(frames)], lib_hand[lib_starts[c] + frames])
    assert (frames == s0 + 1).sum() == (1 if a <= s0 + 1 <= b else 0)
  clips = json.loads((out / "hoi" / "clips.json").read_text())
  assert [c["frames"] for c in clips] == [12, 11, 13]
  assert clips[1]["source_library_frames"] == [3, 14] and clips[1]["sim_start_frame"] == 3
  assert clips[1]["interpolated_frames"] == [1] and clips[2]["interpolated_frames"] == []
  assert clips[2]["review_keep_s"] == [0.06, 0.3] and clips[2]["span"] == [8, 21] and clips[2]["review"] == "review"
  assert clips[1]["split"] == "eval"
  assert np.load(out / "hoi" / "clip_variant.npy").tolist() == [0, 1, 0]
  var = json.loads((out / "hoi" / "variants.json").read_text())["variants"]
  assert [(v["clips"], v["frames"]) for v in var] == [(2, 25), (1, 11)]
  assert (out / "hoi" / "objects" / "box" / "hull.obj").exists()
  assert np.load(out / "root_pos_w.npy").dtype == np.float32 and hand.dtype == np.int8
  q = np.load(out / "root_quat_w.npy")
  np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
  m = json.loads((out / "build_manifest.json").read_text())
  assert m["clips"] == 3 and m["frames"] == 36 and m["truncated"] == {"ds:d": [0.06, 0.3]}


def test_finite_difference_velocities(tmp_path, monkeypatch):
  lib, roll, table = make(tmp_path)
  out = tmp_path / "fd"
  monkeypatch.setattr(sys, "argv", ["b", "--rollout", str(roll), "--lib", str(lib), "--table", str(table),
                                    "--velocities", "fd", "--out", str(out)])  # fmt: skip
  assert B.main() == 0
  ends = np.load(out / "motion_ends.npy")
  jp, jv = np.load(out / "joint_pos.npy"), np.load(out / "joint_vel.npy")
  for s, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
    np.testing.assert_allclose(jv[s:e], np.gradient(jp[s:e].astype(float), B.DT, axis=0), atol=1e-3)
  assert "finite differences" in json.loads((out / "build_manifest.json").read_text())["velocities"]


def test_split_filter(tmp_path, monkeypatch):
  lib, roll, table = make(tmp_path)
  out = tmp_path / "eval"
  monkeypatch.setattr(sys, "argv", ["b", "--rollout", str(roll), "--lib", str(lib), "--table", str(table),
                                    "--split", "eval", "--out", str(out)])  # fmt: skip
  assert B.main() == 0
  assert json.loads((out / "motion_names.json").read_text()) == ["ds:c#0"]
