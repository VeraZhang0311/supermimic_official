"""Build a reference library from a teacher's recorded rollouts: each kept clip's robot and object
motion becomes the simulated states the teacher reached (``sim_rollouts.py`` output).

Frame mapping. The protected eval resets a clip at its start frame s0 and scores the state after
step k against reference frame s0 + k + 1 (mjlab's tracking command advances once right after the
reset). Every source frame is replaced by the simulated state scored against it: frame s0 by the
reset state, frame s0 + k + 1 by the state after step k. Frame s0 + 1, which no step is scored
against, is interpolated halfway between its neighbours (positions and joints linearly, quaternions
by slerp). Frames before s0 have no simulated state and are left out. So frame indices keep their
meaning (clip time = frame x 0.02 s, the eval's ``ref_time_s``), and the teacher replaying its own
rollout from s0 meets every reference frame exactly.

Velocities are the simulator's at the same states (root link, joints, object link; world frame),
so every frame is a state the teacher was in, with its velocity: a reset there resumes the teacher's
rollout. (``build_hoi_dataset.py`` takes central differences of kinematic poses instead; the build
reports how far those would differ.) Frame s0 + 1 gets the mean of its neighbours' velocities.
Hand and foot contact labels and ``ref_intersection`` are the source library's at the same frames
(the labels mark where the motion means contact). Object variants, meshes and joint names are
copied unchanged.

Which clips: the rows of ``--table`` (the review export with ``keep_from_s`` / ``keep_until_s``,
clip time in seconds, empty = whole clip) whose decision is keep, of the ``--split`` given (all
splits if none), in the source library's order.

  python tools/hoi/build_sim_reference.py --rollout DIR --lib SOURCE_LIB --table REVIEW.csv \
      --split train --out NEW_LIB
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hoi_dataset import DT, angular_velocity, unit_wxyz  # noqa: E402

ROOT_FIELDS = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
OBJECT_FIELDS = ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w")
LABEL_FIELDS = ("hand_contact", "foot_contact", "ref_intersection")
QPOS = {"root_pos": (0, 3), "root_quat": (3, 7), "joint_pos": (7, 36), "object_pos": (36, 39), "object_quat": (39, 43)}
SIM_VELOCITY = {  # library field <- sim_rollouts.py array
  "root_lin_vel_w": "root_lin_vel", "root_ang_vel_w": "root_ang_vel", "joint_vel": "joint_vel",
  "object_lin_vel_w": "object_lin_vel", "object_ang_vel_w": "object_ang_vel",
}  # fmt: skip


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
  """Unit wxyz quaternions, the short way round."""
  q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
  d = float(q0 @ q1)
  if d < 0:
    q1, d = -q1, -d
  if d > 0.9995:
    q = q0 + t * (q1 - q0)
    return q / np.linalg.norm(q)
  a = np.arccos(d)
  return (np.sin((1 - t) * a) * q0 + np.sin(t * a) * q1) / np.sin(a)


def frame_map(ref_frame: np.ndarray) -> tuple[int, int]:
  """``(s0, n)``: the clip's start frame and how many source frames ``s0 .. s0 + n - 1`` the
  rollout covers (state k sits on source frame ``ref_frame[k]``: s0, s0 + 2, s0 + 3, ...)."""
  s0 = int(ref_frame[0])
  if len(ref_frame) < 2 or ref_frame[1] != s0 + 2 or not (np.diff(ref_frame[1:]) == 1).all():
    raise ValueError(f"unexpected frame map {ref_frame[:4]}...: wants s0, s0 + 2, s0 + 3, ...")
  return s0, int(ref_frame[-1]) - s0 + 1


def place(values: np.ndarray, ref_frame: np.ndarray, quat: bool = False) -> np.ndarray:
  """Per-state ``values`` on the source frames they were scored against, from s0 on; frame
  s0 + 1 halfway between its neighbours (slerp for wxyz quaternions)."""
  s0, n = frame_map(ref_frame)
  out = np.full((n, values.shape[1]), np.nan)
  out[ref_frame - s0] = values
  out[1] = slerp(out[0], out[2], 0.5) if quat else 0.5 * (out[0] + out[2])
  return out


def mapped_states(qpos: np.ndarray, ref_frame: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
  """The simulated qpos placed on the source frames it was scored against.

  Returns ``(s0, Q, interpolated)``: ``Q[i]`` is the state for source frame ``s0 + i``, for
  ``i`` up to the last scored frame; ``interpolated`` marks the frame filled between neighbours.
  """
  s0, n = frame_map(ref_frame)
  Q = place(qpos, ref_frame)
  for name in ("root_quat", "object_quat"):
    a, b = QPOS[name]
    Q[:, a:b] = place(qpos[:, a:b], ref_frame, quat=True)
  interpolated = np.arange(n) == 1
  return s0, Q, interpolated


def keep_range(s0: int, last: int, keep_from_s: str, keep_until_s: str) -> tuple[int, int]:
  """Source frames ``[a, b]`` (inclusive) to keep, within ``[s0, last]``; times in clip time."""
  a = s0 if keep_from_s in ("", None) else int(round(float(keep_from_s) / DT))
  b = last if keep_until_s in ("", None) else int(round(float(keep_until_s) / DT))
  if not s0 <= a < b <= last:
    raise ValueError(f"keep {keep_from_s!r}..{keep_until_s!r} s gives frames {a}..{b}, outside {s0}..{last}")
  return a, b


def poses_to_fields(Q: np.ndarray) -> dict[str, np.ndarray]:
  """Library per-frame fields from qpos rows, velocities by finite differences as
  build_hoi_dataset.py computes them."""

  def part(name):
    a, b = QPOS[name]
    return Q[:, a:b]

  root_pos, joint_pos, obj_pos = part("root_pos"), part("joint_pos"), part("object_pos")
  root_quat, obj_quat = unit_wxyz(part("root_quat").copy()), unit_wxyz(part("object_quat").copy())
  return {
    "root_pos_w": root_pos,
    "root_quat_w": root_quat,
    "root_lin_vel_w": np.gradient(root_pos, DT, axis=0),
    "root_ang_vel_w": angular_velocity(root_quat),
    "joint_pos": joint_pos,
    "joint_vel": np.gradient(joint_pos, DT, axis=0),
    "object_pos_w": obj_pos,
    "object_quat_w": obj_quat,
    "object_lin_vel_w": np.gradient(obj_pos, DT, axis=0),
    "object_ang_vel_w": angular_velocity(obj_quat),
  }


def clip_fields(z, keep_from_s="", keep_until_s="", velocities="sim") -> tuple[int, int, int, dict, np.ndarray, dict]:
  """One rollout clip as library fields over the kept source frames ``[a, b]``.

  Returns ``(s0, a, b, fields, interpolated, fd_error)``: poses are the simulator's (frame
  s0 + 1 interpolated), velocities the simulator's or (``velocities="fd"``) finite differences of
  the poses; ``fd_error`` holds, at the frames that are neither interpolated nor at an end, how far
  finite differences are from the simulator's velocities.
  """
  ref_frame = z["ref_frame"]
  s0, Q, interp = mapped_states(z["qpos"].astype(np.float64), ref_frame)
  a, b = keep_range(s0, s0 + len(Q) - 1, keep_from_s, keep_until_s)
  sl = slice(a - s0, b - s0 + 1)
  fd = poses_to_fields(Q[sl])
  sim = {k: place(np.asarray(z[src], np.float64), ref_frame)[sl] for k, src in SIM_VELOCITY.items()}
  fields = dict(fd) if velocities == "fd" else {**{k: v for k, v in fd.items() if k not in SIM_VELOCITY}, **sim}
  near = np.zeros(len(Q), bool)
  near[[0, 1, 2]] = True  # the interpolated frame and the two whose differences use it
  inner = ~near[sl]
  inner[[0, -1]] = False
  err = {
    "joint_vel": np.abs(fd["joint_vel"] - sim["joint_vel"])[inner].ravel(),
    **{k.replace("_w", ""): np.linalg.norm(fd[k] - sim[k], axis=1)[inner]
       for k in ("root_lin_vel_w", "root_ang_vel_w", "object_lin_vel_w", "object_ang_vel_w")},
  }  # fmt: skip
  return s0, a, b, fields, interp[sl], err


def read_table(path: Path) -> dict[str, dict]:
  rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
  for r in rows:
    if r["decision"] not in ("keep", "drop"):
      raise SystemExit(f"{r['clip']}: decision {r['decision']!r} (every clip must be keep or drop)")
  return {r["clip"]: r for r in rows}


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--rollout", required=True, help="sim_rollouts.py output (clips.csv, clips/, eval.json)")
  ap.add_argument("--lib", required=True, help="the library the rollout replayed")
  ap.add_argument("--table", required=True, help="review table: clip, decision, keep_from_s, keep_until_s, ...")
  ap.add_argument("--split", action="append", default=[], help="keep only clips of this split (repeatable)")
  ap.add_argument("--velocities", choices=("sim", "fd"), default="sim",
                  help="the simulator's velocities, or finite differences of the new poses (as build_hoi_dataset.py)")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()
  rollout, lib, out = Path(args.rollout), Path(args.lib), Path(args.out)
  if out.exists():
    sys.exit(f"{out} exists")

  table = read_table(Path(args.table))
  names = json.loads((lib / "motion_names.json").read_text())
  lib_clips = json.loads((lib / "hoi" / "clips.json").read_text())
  ends = np.load(lib / "motion_ends.npy")
  starts = np.r_[0, ends[:-1]]
  variant = np.load(lib / "hoi" / "clip_variant.npy")
  joint_names = json.loads((lib / "joint_names.json").read_text())
  if set(table) != set(names):
    sys.exit(f"the table and {lib} name different clips ({len(set(table) ^ set(names))} differ)")
  index = {f"{r['dataset']}:{r['name']}": r for r in csv.DictReader((rollout / "clips.csv").open(encoding="utf-8"))}
  if set(index) != set(names):
    sys.exit(f"the rollout and {lib} name different clips")
  labels = {f: np.load(lib / "hoi" / f"{f}.npy", mmap_mode="r") for f in LABEL_FIELDS}

  kept, fields, entries, clip_variant, checks = [], {f: [] for f in (*ROOT_FIELDS, *OBJECT_FIELDS, *LABEL_FIELDS)}, [], [], []
  for i, name in enumerate(names):
    row = table[name]
    if row["decision"] != "keep" or (args.split and row["split"] not in args.split):
      continue
    rec = index[name]
    z = np.load(rollout / rec["file"])
    if [str(j) for j in z["joint_names"]] != joint_names:
      sys.exit(f"{name}: joint order differs from the library's")
    if not bool(z["scored"]):
      sys.exit(f"{name}: kept but has no scored frame")
    n_src = int(ends[i] - starts[i])
    if int(z["ref_frame"][-1]) != n_src - 1:
      sys.exit(f"{name}: the rollout covers source frames up to {int(z['ref_frame'][-1])}, the clip has {n_src}")
    s0, a, b, f, interp, err = clip_fields(z, row.get("keep_from_s", ""), row.get("keep_until_s", ""), args.velocities)
    checks.append(err)
    for k, v in f.items():
      fields[k].append(v.astype(np.float32))
    g = slice(int(starts[i]) + a, int(starts[i]) + b + 1)
    for k in LABEL_FIELDS:
      fields[k].append(np.asarray(labels[k][g]))
    entry = dict(lib_clips[i])
    span = entry.get("span")
    entry.update(
      split=row["split"],
      frames=b - a + 1,
      reference="sim",
      source_library_frames=[a, b + 1],
      sim_start_frame=s0,
      interpolated_frames=[int(j) for j in np.nonzero(interp)[0]],
      teacher_verdict=row["verdict"],
      review=row["decided_by"],
      ref_intersection_frac=round(float(fields["ref_intersection"][-1].mean()), 3),
      foot_contact_frames=int((fields["foot_contact"][-1] == 1).any(1).sum()),
    )
    if span:
      entry["span"] = [span[0] + a, span[0] + b + 1]
    if row.get("keep_from_s") or row.get("keep_until_s"):
      entry["review_keep_s"] = [float(row[k]) if row.get(k) else None for k in ("keep_from_s", "keep_until_s")]
    if row.get("note"):
      entry["review_note"] = row["note"]
    entries.append(entry)
    kept.append(name)
    clip_variant.append(int(variant[i]))

  if not kept:
    sys.exit("no clip kept")
  (out / "hoi").mkdir(parents=True)
  for k in ROOT_FIELDS:
    np.save(out / f"{k}.npy", np.concatenate(fields[k]))
  for k in (*OBJECT_FIELDS, *LABEL_FIELDS):
    np.save(out / "hoi" / f"{k}.npy", np.concatenate(fields[k]))
  lengths = np.array([e["frames"] for e in entries])
  np.save(out / "motion_ends.npy", np.cumsum(lengths).astype(ends.dtype))
  np.save(out / "hoi" / "clip_variant.npy", np.array(clip_variant, dtype=variant.dtype))
  (out / "motion_names.json").write_text(json.dumps(kept, indent=1))
  shutil.copyfile(lib / "joint_names.json", out / "joint_names.json")
  (out / "hoi" / "clips.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
  variants = json.loads((lib / "hoi" / "variants.json").read_text())
  for v, var in enumerate(variants["variants"]):
    mine = [j for j, cv in enumerate(clip_variant) if cv == v]
    var["clips"], var["frames"] = len(mine), int(lengths[mine].sum())
  (out / "hoi" / "variants.json").write_text(json.dumps(variants, indent=1))
  shutil.copytree(lib / "hoi" / "objects", out / "hoi" / "objects")

  ev = json.loads((rollout / "eval.json").read_text())
  stats = {
    k: {q: round(float(np.percentile(np.concatenate([c[k] for c in checks]), p)), 4) for q, p in (("p50", 50), ("p95", 95), ("p99", 99))}
    for k in checks[0]
  }  # fmt: skip
  manifest = {
    "tool": "tools/hoi/build_sim_reference.py",
    "reference": "simulated states of the teacher's protected-eval rollout",
    "teacher": {k: ev.get(k) for k in ("run_dir", "wandb_run", "physics")},
    "rollout": str(rollout.resolve()),
    "source_library": str(lib.resolve()),
    "table": str(Path(args.table).resolve()),
    "table_sha256": hashlib.sha256(Path(args.table).read_bytes()).hexdigest(),
    "splits": args.split or "all",
    "frame_map": "source frame s0 <- reset state; s0 + k + 1 <- state after step k; s0 + 1 interpolated; frames < s0 dropped",
    "velocities": (
      "the simulator's (root link, joints, object link; world frame); frame s0 + 1 the mean of its neighbours"
      if args.velocities == "sim"
      else "finite differences of the new poses, as build_hoi_dataset.py (central differences, world frame)"
    ),
    "labels": "hand_contact, foot_contact, ref_intersection: the source library's at the same frames",
    "finite_difference_vs_simulator_velocity": stats,
    "clips": len(kept),
    "frames": int(lengths.sum()),
    "review": {k: sum(e["review"] == k for e in entries) for k in sorted({e["review"] for e in entries})},
    "truncated": {kept[j]: e["review_keep_s"] for j, e in enumerate(entries) if "review_keep_s" in e},
    "clip_list_sha256": hashlib.sha256("\n".join(kept).encode()).hexdigest(),
  }
  (out / "build_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
  print(f"{out}: {len(kept)} clips, {int(lengths.sum())} frames ({manifest['review']}, {len(manifest['truncated'])} truncated)")
  for k, v in stats.items():
    print(f"  finite-difference {k} vs the simulator's: {v}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
