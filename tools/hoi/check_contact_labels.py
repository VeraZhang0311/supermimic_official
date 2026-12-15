"""Compare the student's geometric contact labels with the simulator's contact forces.

``supermimic.student.contact.ContactLabels`` calls a limb in contact when its collision
surface is within ``gap_m`` of the object in the reference state. On a simulated
reference (``build_sim_reference.py``) the states are those of a recorded teacher
rollout (``sim_rollouts.py``), which also saved each limb's net contact force with
the object per step. This maps the forces onto the library's frames (the builder's
frame map: the state after step k sits on source frame s0 + k + 1, frame s0 + 1 is
interpolated) and reports, per limb, gap threshold and force threshold (``FORCES``),
how the labels agree with "force > threshold" (precision, recall), and the onset
timing at the default gap against ``--force-n``: both signals with breaks of up to
``--close`` frames closed, each force run's start against the nearest label run start
and the other way round.

Runs on the CPU (the task's MuJoCo model compiled without the simulator).

  python tools/hoi/check_contact_labels.py --lib SIMREF_LIB [--rollout DIR] --out check.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sim_reference import place  # noqa: E402

DT = 0.02  # library frames (50 Hz), the student's control step

GAPS = (0.003, 0.005, 0.01, 0.015, 0.02, 0.03)
FORCES = (0.5, 5.0, 20.0)


def onsets(x: np.ndarray) -> np.ndarray:
  """Frames where a boolean run starts."""
  return np.nonzero(x & ~np.r_[False, x[:-1]])[0]


def close_runs(x: np.ndarray, starts: np.ndarray, ends: np.ndarray, gap: int) -> np.ndarray:
  """``x`` (T,) with breaks of at most ``gap`` frames inside a clip filled."""
  out = x.copy()
  for a, b in zip(starts, ends, strict=True):
    seg = out[a:b]
    on = np.nonzero(seg)[0]
    if len(on) < 2:
      continue
    for i, j in zip(on[:-1], on[1:], strict=True):
      if 1 < j - i <= gap + 1:
        seg[i + 1 : j] = True
  return out


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--lib", required=True)
  ap.add_argument("--rollout", help="sim_rollouts.py output; default: the library's build manifest")
  ap.add_argument("--force-n", type=float, default=5.0, help="contact force for the onset comparison")
  ap.add_argument("--close", type=int, default=10, help="breaks (frames) closed before comparing onsets")
  ap.add_argument("--threads", type=int, default=8)
  ap.add_argument("--chunk", type=int, default=2048)
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  import torch
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.forward_kinematics import ForwardKinematics

  import supermimic.tasks  # noqa: F401
  from supermimic.hoi.env_cfg import configure_hoi_env
  from supermimic.hoi.library import HoiLibrary
  from supermimic.student.contact import LIMB_LINKS, ContactLabelCfg, ContactLabels
  from supermimic.student.model import LIMBS

  lib_dir = Path(args.lib)
  rollout = Path(args.rollout or json.loads((lib_dir / "build_manifest.json").read_text())["rollout"])
  torch.set_num_threads(args.threads)
  # The task's own model (robot, object, floors), compiled on the CPU: no simulator needed.
  from mjlab.scene import Scene

  env_cfg = load_env_cfg("SuperMimic-HOI-G1", play=False)
  configure_hoi_env(env_cfg, str(lib_dir))
  mj_model = Scene(env_cfg.scene, device="cpu").compile()
  body = {mj_model.body(i).name: i for i in range(mj_model.nbody)}
  root = next(i for n, i in body.items() if n.endswith("/pelvis") or n == "pelvis")
  prefix = mj_model.body(root).name[: -len("pelvis")]
  joint_names = json.loads((lib_dir / "joint_names.json").read_text())
  q_adr = [int(mj_model.jnt_qposadr[mj_model.joint(prefix + j).id]) for j in joint_names]
  ids = torch.tensor([root] + [body[prefix + n] for n in LIMB_LINKS])
  fk = ForwardKinematics(mj_model, ids, torch.tensor(q_adr), torch.arange(1, 1 + len(LIMB_LINKS)))
  load = lambda name: torch.from_numpy(np.load(lib_dir / f"{name}.npy")).float()  # noqa: E731
  motion = SimpleNamespace(
    root_pos_w=load("root_pos_w"), root_quat_w=load("root_quat_w"), joint_pos=load("joint_pos"),
    root_lin_vel_w=load("root_lin_vel_w"), root_ang_vel_w=load("root_ang_vel_w"), joint_vel=load("joint_vel"),
    motion_ends=torch.from_numpy(np.load(lib_dir / "motion_ends.npy")).long(),
  )  # fmt: skip
  lib = HoiLibrary(lib_dir, "cpu", bin_seconds=1.0, dt=DT)
  t0 = time.time()
  labels = ContactLabels(lib, motion, fk, list(LIMB_LINKS), DT, ContactLabelCfg(gap_m=max(GAPS), chunk=args.chunk))
  print(f"labels of {len(motion.root_pos_w)} frames in {time.time() - t0:.0f} s", flush=True)
  gap = labels.gap.cpu().numpy()  # (T, 4)

  clips = json.loads((lib_dir / "hoi" / "clips.json").read_text())
  ends = np.load(lib_dir / "motion_ends.npy")
  starts = np.r_[0, ends[:-1]]
  index = {f"{r['dataset']}:{r['name']}": r for r in csv.DictReader((rollout / "clips.csv").open(encoding="utf-8"))}
  force = np.full(gap.shape, np.nan)
  for c, clip in enumerate(clips):
    z = np.load(rollout / index[f"{clip['dataset']}:{clip['name']}"]["file"])
    names_z = [str(n) for n in z["contact_names"]]
    cols = [names_z.index(limb) for limb in LIMBS]
    step_force = np.linalg.norm(z["contact_force"][:, cols], axis=-1)  # (n, 4)
    state_force = np.r_[step_force[:1], step_force]  # the reset state takes step 0's
    placed = place(state_force.astype(np.float64), z["ref_frame"])
    s0 = int(clip["sim_start_frame"])
    a, b1 = clip["source_library_frames"]
    seg = placed[a - s0 : b1 - s0]
    if len(seg) != ends[c] - starts[c]:
      raise ValueError(f"{clip['name']}: {len(seg)} placed frames, the library has {ends[c] - starts[c]}")
    force[starts[c] : ends[c]] = seg

  report = {"lib": str(lib_dir), "rollout": str(rollout), "frames": int(len(gap)), "limbs": {}}
  default_gap = ContactLabelCfg().gap_m
  for j, limb in enumerate(LIMBS):
    out = report["limbs"][limb] = {"by_force": {}}
    print(f"{limb}:")
    for fn in FORCES:
      t = force[:, j] > fn
      rows = {}
      for g in GAPS:
        pred = gap[:, j] <= g
        tp = int((pred & t).sum())
        rows[str(g)] = {"precision": tp / max(1, int(pred.sum())), "recall": tp / max(1, int(t.sum())), "label_frames": int(pred.sum())}
      out["by_force"][str(fn)] = {
        "force_frames": int(t.sum()),
        "gap_at_force_m": np.percentile(gap[t, j], [50, 90, 99]).round(4).tolist() if t.any() else None,
        "by_gap": rows,
      }
      line = " ".join(f"{g}:{r['precision']:.2f}/{r['recall']:.2f}" for g, r in rows.items())
      print(f"  force > {fn} N ({int(t.sum())} frames), gap precision/recall {line}")
    # Onsets at the default gap against force > --force-n, both closed over short breaks.
    t = close_runs(force[:, j] > args.force_n, starts, ends, args.close)
    pred = close_runs(gap[:, j] <= default_gap, starts, ends, args.close)
    f2l, l2f = [], []
    for c in range(len(clips)):
      sl = slice(starts[c], ends[c])
      fo, lo = onsets(t[sl]), onsets(pred[sl])
      for a_, b_, acc in ((fo, lo, f2l), (lo, fo, l2f)):
        for f in a_:
          if len(b_):
            d = b_ - f
            acc.append(int(d[np.abs(d).argmin()]))
    for key, lag in (("force_onset_to_label", np.asarray(f2l)), ("label_onset_to_force", np.asarray(l2f))):
      out[key] = {
        "runs": int(len(lag)),
        "median": float(np.median(lag)) if len(lag) else None,
        "within_2": float((np.abs(lag) <= 2).mean()) if len(lag) else None,
        "within_5": float((np.abs(lag) <= 5).mean()) if len(lag) else None,
        "within_25": float((np.abs(lag) <= 25).mean()) if len(lag) else None,
      }
      print(f"  {key} (runs closed over {args.close}-frame breaks): {out[key]}")
  Path(args.out).write_text(json.dumps(report, indent=1))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
