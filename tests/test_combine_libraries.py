"""tools/hoi/combine_libraries.py: concatenating packed HOI libraries and dropping clips."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.hoi_fixtures import CLIP_LENGTHS, CLIP_VARIANT, make_library

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import combine_libraries  # noqa: E402


def library(root: Path, prefix: str, offset: float) -> Path:
  """The fixture library plus the files a packed library also holds, with its own clip names."""
  make_library(root)
  names = [f"{prefix}{i}" for i in range(len(CLIP_LENGTHS))]
  (root / "motion_names.json").write_text(json.dumps(names))
  (root / "joint_names.json").write_text(json.dumps(["j0", "j1"]))
  (root / "hoi" / "clips.json").write_text(json.dumps([{"name": n, "frames": f} for n, f in zip(names, CLIP_LENGTHS, strict=True)]))
  total = sum(CLIP_LENGTHS)
  np.save(root / "root_pos_w.npy", offset + np.arange(total * 3, dtype=np.float32).reshape(total, 3))
  return root


def run(monkeypatch, *argv: str) -> None:
  monkeypatch.setattr(sys, "argv", ["combine_libraries.py", *argv])
  assert combine_libraries.main() == 0


def test_combine_with_splits_and_exclusion(tmp_path, monkeypatch):
  a, b = library(tmp_path / "a", "a", 0.0), library(tmp_path / "b", "b", 1e4)
  drop = tmp_path / "drop.txt"
  drop.write_text("# not trained\na1  # a comment\n")
  out = tmp_path / "out"
  run(monkeypatch, "--lib", str(a), "--split", "train", "--lib", str(b), "--split", "eval", "--exclude", str(drop),
      "--out", str(out))
  names = json.loads((out / "motion_names.json").read_text())
  assert names == ["a0", "a2", "b0", "b1", "b2"]
  lengths = [CLIP_LENGTHS[0], CLIP_LENGTHS[2], *CLIP_LENGTHS]
  ends = np.load(out / "motion_ends.npy")
  assert ends.tolist() == np.cumsum(lengths).tolist()
  assert np.load(out / "hoi" / "clip_variant.npy").tolist() == [CLIP_VARIANT[0], CLIP_VARIANT[2], *CLIP_VARIANT]
  # Every clip's frames are its source's frames.
  root = np.load(out / "root_pos_w.npy")
  src_starts = np.r_[0, np.cumsum(CLIP_LENGTHS)[:-1]]
  sources = [(a, 0), (a, 2), (b, 0), (b, 1), (b, 2)]
  for k, (lib, i) in enumerate(sources):
    s = 0 if k == 0 else ends[k - 1]
    src = np.load(lib / "root_pos_w.npy")[src_starts[i] : src_starts[i] + CLIP_LENGTHS[i]]
    np.testing.assert_array_equal(root[s : ends[k]], src)
    np.testing.assert_array_equal(
      np.load(out / "hoi" / "object_pos_w.npy")[s : ends[k]],
      np.load(lib / "hoi" / "object_pos_w.npy")[src_starts[i] : src_starts[i] + CLIP_LENGTHS[i]],
    )
  clips = json.loads((out / "hoi" / "clips.json").read_text())
  assert [c["split"] for c in clips] == ["train", "train", "eval", "eval", "eval"]
  variants = json.loads((out / "hoi" / "variants.json").read_text())["variants"]
  assert [v["clips"] for v in variants] == [4, 1]
  assert sum(v["frames"] for v in variants) == ends[-1]
  assert (out / "hoi" / "objects" / "largebox" / "sdf.npz").exists()
  manifest = json.loads((out / "build_manifest.json").read_text())
  assert manifest["excluded"] == ["a1"] and manifest["clips"] == 5


def test_cut_start_drops_first_frames_and_renames(tmp_path, monkeypatch):
  a = library(tmp_path / "a", "a", 0.0)
  hoi = a / "hoi"
  total = sum(CLIP_LENGTHS)
  inter = np.zeros(total, bool)
  inter[:30] = True  # all in clip a0's first 30 frames
  np.save(hoi / "ref_intersection.npy", inter)
  np.save(hoi / "foot_contact.npy", np.zeros((total, 2), np.int8))
  clips = json.loads((hoi / "clips.json").read_text())
  clips[0] |= {"span": [5, 5 + CLIP_LENGTHS[0]], "ref_intersection_frac": 0.25, "foot_contact_frames": 0}
  (hoi / "clips.json").write_text(json.dumps(clips))
  out = tmp_path / "out"
  run(monkeypatch, "--lib", str(a), "--cut-start", "a0=20", "--cut-start", "a2=10", "--out", str(out))
  assert json.loads((out / "motion_names.json").read_text()) == ["a0#0", "a1", "a2#0"]
  lengths = [CLIP_LENGTHS[0] - 20, CLIP_LENGTHS[1], CLIP_LENGTHS[2] - 10]
  ends = np.load(out / "motion_ends.npy")
  assert ends.tolist() == np.cumsum(lengths).tolist()
  src = np.load(a / "root_pos_w.npy")
  src_starts = np.r_[0, np.cumsum(CLIP_LENGTHS)[:-1]]
  root = np.load(out / "root_pos_w.npy")
  for k, cut in enumerate((20, 0, 10)):
    s = 0 if k == 0 else ends[k - 1]
    np.testing.assert_array_equal(root[s : ends[k]], src[src_starts[k] + cut : src_starts[k] + CLIP_LENGTHS[k]])
  out_clips = json.loads((out / "hoi" / "clips.json").read_text())
  assert out_clips[0] == clips[0] | {
    "name": "a0#0", "frames": lengths[0], "trimmed": True, "cut_start": 20, "span": [25, 5 + CLIP_LENGTHS[0]],
    "ref_intersection_frac": round(10 / lengths[0], 3), "foot_contact_frames": 0,
  }  # fmt: skip
  assert out_clips[1] == clips[1] and out_clips[2]["cut_start"] == 10
  variants = json.loads((out / "hoi" / "variants.json").read_text())["variants"]
  assert sum(v["frames"] for v in variants) == ends[-1]
  assert json.loads((out / "build_manifest.json").read_text())["cut_start"] == {"a0#0": 20, "a2#0": 10}


def test_cut_start_refuses_bad_cuts(tmp_path, monkeypatch):
  a = library(tmp_path / "a", "a", 0.0)
  for k, (argv, message) in enumerate((
    (["--cut-start", f"a2={CLIP_LENGTHS[2] - 1}"], "leaves 1 of"),
    (["--cut-start", "a9=5"], "names no clip"),
    (["--cut-start", "a1=5", "--cut-start", "a1=6"], None),
  )):
    monkeypatch.setattr(sys, "argv", ["x", "--lib", str(a), *argv, "--out", str(tmp_path / f"o{k}")])
    with pytest.raises(SystemExit, match=message):
      combine_libraries.main()
  with pytest.raises(Exception, match="FRAME >= 1"):
    combine_libraries.parse_cut("a0=0")
  assert combine_libraries.parse_cut("ultra:clip#0=17") == ("ultra:clip#0", 17)


def test_piece_names_are_not_comments(tmp_path):
  path = tmp_path / "names.txt"
  path.write_text("# header\nclip#0\nother  # why\n\n")
  assert combine_libraries.read_names(path) == ["clip#0", "other"]


def test_refuses_other_geometry_and_unknown_names(tmp_path, monkeypatch):
  a, b = library(tmp_path / "a", "a", 0.0), library(tmp_path / "b", "b", 1e4)
  path = b / "hoi" / "variants.json"
  variants = json.loads(path.read_text())
  variants["variants"][0]["geometry_sha256"] = "other"
  path.write_text(json.dumps(variants))
  monkeypatch.setattr(sys, "argv", ["x", "--lib", str(a), "--lib", str(b), "--out", str(tmp_path / "o1")])
  with pytest.raises(SystemExit, match="other object variants"):
    combine_libraries.main()
  drop = tmp_path / "drop.txt"
  drop.write_text("a9\n")
  monkeypatch.setattr(sys, "argv", ["x", "--lib", str(a), "--exclude", str(drop), "--out", str(tmp_path / "o2")])
  with pytest.raises(SystemExit, match="names no clip"):
    combine_libraries.main()
