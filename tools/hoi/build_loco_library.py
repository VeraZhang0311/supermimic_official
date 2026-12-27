"""Pick walking, turning and standing clips of BONES-SEED for the locomotion teacher.

Reads the packed SEED library on the G1 (``index.json`` + ``states.npy``: per frame
joint pos / vel, root pos / quat / vel, tracked bodies; 50 fps) and writes a training
and an evaluation library in mjlab's packed layout plus ``loco/clips.json`` (name,
kind, performer, trajectory statistics per clip).

A clip's file name only says that it is plain locomotion (``PLAIN``: no props, injuries,
gestures, crouching or running). Its kind (``supermimic.loco.KINDS``) comes from what the
root does. Each kind gets its share of minutes, spread over performers. A tenth of the
performers is held out: the evaluation library is theirs alone.

Every clip is checked on the robot's own model: the stored body positions must match its
forward kinematics, and the clip is shifted vertically so that its feet touch the floor.

  python tools/hoi/build_loco_library.py --seed-library DIR --out TRAIN_DIR --eval-out EVAL_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from supermimic.loco import KINDS

PLAIN = re.compile(
  r"^(walk_ff_(start|loop|stop)_\d+(_R)?|walk_(forward|backward)_(start|loop|stop)"
  r"|walk_sideway_(045|090|135|left|right)_(start|loop|stop)|walk_arc_cw_(start|loop|stop)(_R)?"
  r"|arc_walk_left_(start|loop|stop)|turn_walk_\d+(_R)?|turn_start_walk_\d+|(neutral_)?walk_180_R"
  r"|walk_forward_normal|idle_turn_\d+(_R|_L)?(_long)?|neutral_idle_turn_360|step_rotate_idle_\d+"
  r"|(neutral_)?idle_loop)_\d{3}$"
)
MINUTES = {"stand": 10, "turn": 15, "forward": 25, "backward": 15, "side": 25, "curve": 25}
EVAL_CLIPS_PER_KIND = 16
FPS = 50
FIELDS = {"joint_pos": slice(0, 29), "joint_vel": slice(29, 58), "root_pos_w": slice(58, 61),
          "root_quat_w": slice(61, 65), "root_lin_vel_w": slice(65, 68), "root_ang_vel_w": slice(68, 71)}  # fmt: skip
BODY_POS = slice(71, 71 + 42)
FK_STRIDE = 5
LIMITS = {"seconds": (2.5, 30.0), "speed": (0.0, 1.5), "tilt_deg": (0.0, 25.0), "joint_vel": (0.0, 20.0),
          "floor_shift": (-0.04, 0.04), "foot_lift": (0.0, 0.05), "fk_err": (0.0, 0.005),
          "limit_excess": (0.0, 0.1)}  # fmt: skip
"""Clips outside any of these are dropped (units: s, m/s, deg, rad/s, m, m, m, rad)."""


def performer(name: str) -> str:
  """``walk_ff_loop_360_002__A045_M`` -> ``A045`` (``_M``: the mirrored take)."""
  return name.partition("__")[2].removesuffix("_M")


def held_out(who: str) -> bool:
  return int(hashlib.md5(who.encode()).hexdigest(), 16) % 10 == 0


def yaw_of(quat: np.ndarray) -> np.ndarray:
  w, x, y, z = quat.T
  return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def trajectory(root_pos: np.ndarray, root_quat: np.ndarray) -> dict[str, float]:
  """What the root does: metres walked, heading range, and the walking direction in the
  heading frame (0 forward, 90 left, 180 backward), over the frames that move."""
  v = np.gradient(root_pos[:, :2], 1 / FPS, axis=0)
  yaw = yaw_of(root_quat)
  speed = np.linalg.norm(v, axis=1)
  moving = speed > 0.3
  fwd = v[:, 0] * np.cos(yaw) + v[:, 1] * np.sin(yaw)
  left = v[:, 1] * np.cos(yaw) - v[:, 0] * np.sin(yaw)
  direction = float(np.degrees(np.arctan2(left[moving].mean(), fwd[moving].mean()))) if moving.any() else 0.0
  return {
    "path": float(speed.sum() / FPS), "heading_range": float(np.degrees(np.ptp(yaw))),
    "direction": direction, "speed": float(np.percentile(speed, 95)),
  }  # fmt: skip


def kind_of(t: dict[str, float]) -> str | None:
  """The clip's kind, or None between kinds (a step or two)."""
  if t["path"] < 0.3 and t["heading_range"] < 20:
    return "stand"
  if t["path"] < 1.0:
    return "turn" if t["heading_range"] >= 45 else None
  if t["heading_range"] >= 45:
    return "curve"
  off = abs(t["direction"])
  return "forward" if off < 30 else "backward" if off > 150 else "side"


def pick(clips: list[dict], minutes: float, rng: np.random.Generator) -> list[dict]:
  """One clip per performer in turn, in random order, until ``minutes`` are filled."""
  by_performer = defaultdict(list)
  for i in rng.permutation(len(clips)):
    by_performer[clips[i]["performer"]].append(clips[i])
  out, frames = [], 0
  while by_performer and frames < minutes * 60 * FPS:
    for who in list(by_performer):
      if frames >= minutes * 60 * FPS:
        break
      out.append(by_performer[who].pop())
      frames += out[-1]["frames"]
      if not by_performer[who]:
        del by_performer[who]
  return out


_W: dict = {}


def _init_worker(states: str, body_names: list[str]) -> None:
  import mujoco

  from supermimic.hoi.assets import g1_hoi_spec

  m = g1_hoi_spec().compile()
  feet = [g for g in range(m.ngeom) if re.fullmatch(r"(left|right)_foot[1-7]_collision", m.geom(g).name)]
  assert len(feet) == 14 and all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE for g in feet)
  _W.update(m=m, d=mujoco.MjData(m), x=np.load(states, mmap_mode="r"), feet=feet,
            bodies=[m.body(b).id for b in body_names], joints=m.jnt_qposadr[1:30], limits=m.jnt_range[1:30])


def _describe(clip: dict) -> dict:
  """Trajectory, kind and quality of one clip; ``ok`` says whether it is usable."""
  import mujoco

  m, d = _W["m"], _W["d"]
  s = np.asarray(_W["x"][clip["offset"] : clip["offset"] + clip["frames"]], dtype=np.float64)
  f = {k: s[:, v] for k, v in FIELDS.items()}
  t = trajectory(f["root_pos_w"], f["root_quat_w"])
  lowest, fk_err = [], 0.0
  for i in range(0, len(s), FK_STRIDE):
    d.qpos[:3], d.qpos[3:7], d.qpos[_W["joints"]] = f["root_pos_w"][i], f["root_quat_w"][i], f["joint_pos"][i]
    mujoco.mj_kinematics(m, d)
    fk_err = max(fk_err, float(np.abs(d.xpos[_W["bodies"]] - s[i, BODY_POS].reshape(-1, 3)).max()))
    axis = d.geom_xmat[_W["feet"]].reshape(-1, 3, 3)[:, 2, 2]
    size = m.geom_size[_W["feet"]]
    lowest.append(float((d.geom_xpos[_W["feet"], 2] - np.abs(axis) * size[:, 1] - size[:, 0]).min()))
  up = 1 - 2 * (f["root_quat_w"][:, 1:3] ** 2).sum(1)
  over = np.maximum(f["joint_pos"] - _W["limits"][:, 1], _W["limits"][:, 0] - f["joint_pos"])
  t |= {
    "seconds": len(s) / FPS, "tilt_deg": float(np.degrees(np.arccos(np.clip(up, -1, 1))).max()),
    "joint_vel": float(np.abs(f["joint_vel"]).max()), "floor_shift": -float(np.median(lowest)),
    "foot_lift": float(np.percentile(lowest, 95) - np.percentile(lowest, 5)), "fk_err": fk_err,
    "limit_excess": max(0.0, float(over.max())),
  }  # fmt: skip
  bad = [k for k, (lo, hi) in LIMITS.items() if not lo <= t[k] <= hi]
  return {**clip, "performer": performer(clip["name"]), "kind": kind_of(t), "bad": bad, **t}


def write_library(out: Path, clips: list[dict], states: np.ndarray, joint_names: list[str], source: str) -> None:
  out.mkdir(parents=True)
  (out / "loco").mkdir()
  data = np.concatenate([np.asarray(states[c["offset"] : c["offset"] + c["frames"], :71]) for c in clips])
  shift = np.repeat([c["floor_shift"] for c in clips], [c["frames"] for c in clips])
  for name, cols in FIELDS.items():
    x = data[:, cols].astype(np.float32)
    if name == "root_pos_w":
      x[:, 2] += shift.astype(np.float32)
    np.save(out / f"{name}.npy", x)
  np.save(out / "motion_ends.npy", np.cumsum([c["frames"] for c in clips]))
  (out / "motion_names.json").write_text(json.dumps([c["name"] for c in clips]))
  (out / "joint_names.json").write_text(json.dumps(joint_names))
  keep = ("name", "kind", "performer", "frames", "path", "heading_range", "direction", "speed", "floor_shift")
  (out / "loco" / "clips.json").write_text(json.dumps([{k: c[k] for k in keep} for c in clips]))
  (out / "build_manifest.json").write_text(json.dumps({
    "source": source, "minutes": {k: sum(c["frames"] for c in clips if c["kind"] == k) / 60 / FPS for k in KINDS},
    "clips": Counter(c["kind"] for c in clips), "performers": len({c["performer"] for c in clips}),
  }, indent=1))  # fmt: skip


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--seed-library", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--eval-out", required=True)
  ap.add_argument("--workers", type=int, default=16)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  src, out, eval_out = Path(args.seed_library), Path(args.out), Path(args.eval_out)
  for p in (out, eval_out):
    if p.exists():
      ap.error(f"{p} exists")
  index = json.loads((src / "index.json").read_text())
  assert index["quaternion_order"] == "wxyz" and index["root_body"] == "pelvis"
  states = src / index["state_file"]
  plain = [{k: c[k] for k in ("name", "offset", "frames")} for c in index["clips"]
           if PLAIN.match(c["name"].partition("__")[0]) and c["fps"] == FPS]  # fmt: skip
  with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(str(states), index["body_names"])) as ex:
    clips = list(ex.map(_describe, plain, chunksize=32))
  print(f"{len(clips)} plain clips; dropped for", dict(Counter(b for c in clips for b in c["bad"])))
  for k in LIMITS:
    print(f"  {k:12s} p1/50/99 =", *(f"{np.percentile([c[k] for c in clips], p):.4f}" for p in (1, 50, 99)))
  good = [c for c in clips if not c["bad"] and c["kind"]]
  rng = np.random.default_rng(args.seed)
  train, evals = [], []
  for kind in KINDS:
    mine = [c for c in good if c["kind"] == kind]
    train += pick([c for c in mine if not held_out(c["performer"])], MINUTES[kind], rng)
    test = [c for c in mine if held_out(c["performer"])]
    evals += pick(test, np.inf, rng)[:EVAL_CLIPS_PER_KIND]
  x = np.load(states, mmap_mode="r")
  joints = [str(j) for j in index["joint_names"]]
  for path, chosen in ((out, train), (eval_out, evals)):
    write_library(path, chosen, x, joints, str(src))
    print(path, (path / "build_manifest.json").read_text())
    for kind in KINDS:
      r = [c for c in chosen if c["kind"] == kind]
      print(f"  {kind:8s} {len(r):4d} clips, median path {np.median([c['path'] for c in r]):.2f} m, "
            f"heading range {np.median([c['heading_range'] for c in r]):.0f} deg, speed {np.median([c['speed'] for c in r]):.2f} m/s, "
            f"from {Counter(re.sub(r'_[0-9]{3}$', '', c['name'].partition('__')[0]) for c in r).most_common(4)}")


if __name__ == "__main__":
  main()
