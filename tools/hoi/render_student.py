"""Replay the student's protected evaluation in every mode and render chosen clips with
the modes side by side (dense | vr3pt | planner) into one video.

``rollout`` (cluster, GPU) loads a saved ``student.pt`` and plays every held-out clip
once per mode exactly as the in-training evaluation does
(``StudentEvaluator.run_student``). Per mode it saves every world's simulated and
reference state, the per-frame errors and the per-clip verdicts, the VR points (head
and both hands) of the reference and of the robot, and the planner's keyframes
(current and past: pelvis pose, hands, feet, object pose), plus the scene model
(``scene.mjb``).

``bundle`` (where ``scene.mjb`` loads) picks ``--per-type`` clips per object type by one
mode's verdicts (``--select``, default dense): ``--passes`` passing, the rest failing
(``render_eval.choose``), and cuts them into a small portable bundle.

``render`` (any machine with MuJoCo, Pillow and ffmpeg) draws each clip as three panels
under one camera: each mode's robot and object. The dense panel (``--ref-overlay``) adds
the reference as a translucent blue ghost (its hands red while the reference labels
contact). The vr3pt panel adds the reference paths of the head and both hands over a
``--vr-window`` (1 s): the last 0.5 s faint, the next 0.5 s bright, the seven target slots
as dots, the robot's own points white. The planner panel adds the keyframes in yellow
(pelvis with heading, hands, feet, the object pose; past keyframes faint). It
writes one mp4 per clip and concatenates them after a title card into ``all.mp4``.
``--objects`` holds each type's unscaled OMOMO mesh (``hoi_share/.../objects``); the
HOI-Retarget variants are scaled by 0.83, checked against the library's own geometry.

  python tools/hoi/render_student.py rollout --student PT --train-lib LIB --eval-lib EVAL --out DIR   # cluster GPU
  python tools/hoi/render_student.py bundle --out DIR --bundle B --label "student iter 13000"
  python tools/hoi/render_student.py render --bundle B --videos V --urdf g1_29dof.urdf --objects OBJS --jobs 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_eval as R  # noqa: E402

FRAME_KEYS = (
  "qpos", "ref_qpos", "ref_hand_contact", "vr_ref", "vr_sim",
  "kf_body", "kf_pelvis_quat", "kf_object", "kf_valid", "kf_remaining_s",
)  # fmt: skip
ERRORS = (
  "body_err_m", "left_hand_err_m", "right_hand_err_m", "object_pos_err_m",
  "object_ori_err_deg", "joint_rmse_rad",
)  # fmt: skip
VERDICT_KEYS = ("scored", "body_and_object_pose_pass", "phc_pass", "object_pose_pass", "fell", "first_fail_s")
DATASET_SCALE = {"hoi_retarget": 0.83, "ultra": 1.0}
"""Object scale per source dataset (hoi_share README); checked against the library."""

# ---------------------------------------------------------------- rollout


def _plain(v):
  """JSON-safe scalar (numpy / torch numbers to float, None kept)."""
  if v is None or isinstance(v, str):
    return v
  if isinstance(v, (bool, np.bool_)):
    return bool(v)
  try:
    return float(v)
  except (TypeError, ValueError):
    return None


def rollout(args) -> None:
  import mujoco
  import torch
  from mjlab.utils.lab_api.math import quat_apply

  from supermimic.scripts.train_utils import setup_device
  from supermimic.student import model as M
  from supermimic.student.condition import FOOT_BODIES, MODES, STANDARD_STEPS, VIRTUAL_BODIES, StudentInputsCfg
  from supermimic.student.dagger import DaggerCfg, DaggerRunner, load_student
  from supermimic.student.evaluate import StudentEvaluator, summary
  from supermimic.student.teacher import TeacherCfg

  class Recording(StudentEvaluator):
    """StudentEvaluator that also keeps every world's states, VR points and keyframes."""

    def _record(self, rec, valid, robot, obj, origins) -> None:
      super()._record(rec, valid, robot, obj, origins)
      raw, motion, lib, t = self.env.unwrapped, self.cmd.motion, self.cmd.lib, self.cmd.time_steps
      f, inp = self.frames, self.inputs
      qpos = raw.sim.data.qpos.clone()
      for adr in self.free_adr:
        qpos[:, adr : adr + 3] -= origins
      ref = torch.zeros_like(qpos)
      ref[:, self.robot_adr : self.robot_adr + 3] = motion.root_pos_w[t]
      ref[:, self.robot_adr + 3 : self.robot_adr + 7] = motion.root_quat_w[t]
      ref[:, self.joint_adr] = motion.joint_pos[t]
      ref[:, self.object_adr : self.object_adr + 3] = lib.object_pos_w[t]
      ref[:, self.object_adr + 3 : self.object_adr + 7] = lib.object_quat_w[t]
      f["qpos"].append(qpos)
      f["ref_qpos"].append(ref)
      f["ref_hand_contact"].append(lib.hand_contact[t] == 1)
      # VR points: the reference's at the scored frame (as ref_qpos), the robot's now.
      pos, _, _ = inp._bodies(t[:, None])
      f["vr_ref"].append(pos[:, 0, [inp.head, *inp.hands]])
      d = robot.data
      ppos = d.body_link_pos_w[:, inp.virtual_parent] - origins[:, None]
      pquat = d.body_link_quat_w[:, inp.virtual_parent]
      f["vr_sim"].append(ppos + quat_apply(pquat, inp.virtual_offset.expand_as(ppos)))
      # Planner keyframes this step saw: the current one (deadline) and the past ones.
      frames = torch.cat([inp.deadline[:, None], inp.past_deadline], dim=1)
      kpos, kquat, _ = inp._bodies(frames)
      f["kf_body"].append(kpos[:, :, self.kf_index])
      f["kf_pelvis_quat"].append(kquat[:, :, 0])
      f["kf_object"].append(torch.cat([lib.object_pos_w[frames], lib.object_quat_w[frames]], dim=-1))
      f["kf_valid"].append(torch.cat([torch.ones_like(inp.past_valid[:, :1]), inp.past_valid], dim=1))
      f["kf_remaining_s"].append((inp.deadline - t).clamp(min=0).float() * inp.dt)
      self.recorded = rec

  device = setup_device(None)
  payload = torch.load(args.student, map_location="cpu", weights_only=False)
  teacher = args.teacher or payload["teacher"]
  cfg = DaggerCfg(
    train_library=args.train_lib, eval_library=None, teacher=TeacherCfg(checkpoint=teacher),
    num_envs=args.num_envs, sampling="uniform", model=M.StudentModelCfg(**payload["model_cfg"]),
    inputs=StudentInputsCfg(**payload["inputs_cfg"]),
  )  # fmt: skip
  runner = DaggerRunner(cfg, device)
  ev = Recording(
    runner.teacher, cfg.train_library, args.eval_lib, cfg.inputs, runner.shape_points,
    physics=cfg.physics, action_contract=cfg.action_contract, device=device,
  )  # fmt: skip
  student = load_student(args.student, device)
  raw = ev.env.unwrapped
  mjm = raw.sim.mj_model
  robot, obj = raw.scene["robot"], ev.cmd.object
  free = [j for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
  ev.free_adr = [int(mjm.jnt_qposadr[j]) for j in free]
  obj_body = int(obj.indexing.body_ids[0])
  ev.object_adr = next(int(mjm.jnt_qposadr[j]) for j in free if mjm.jnt_bodyid[j] == obj_body)
  ev.robot_adr = next(a for a in ev.free_adr if a != ev.object_adr)
  ev.joint_adr = robot.indexing.joint_q_adr
  # Keyframe bodies, in StudentInputs' body list (the robot's bodies, then the virtual ones).
  names = list(robot.body_names) + [v[0] for v in VIRTUAL_BODIES]
  if names[0] != "pelvis":
    raise SystemExit(f"body 0 is {names[0]}, the keyframe root waypoint expects the pelvis")
  ev.kf_index = [0, names.index("left_hand"), names.index("right_hand"), *(names.index(b) for b in FOOT_BODIES)]

  modes = args.modes.split(",")
  saved, report = {}, {}
  for mode in modes:
    ev.frames = {k: [] for k in FRAME_KEYS}
    t0 = time.time()
    row = ev.run_student(student, MODES.index(mode))
    print(f"[EVAL] replay {summary(row, mode)} ({time.time() - t0:.0f} s)", flush=True)
    for k, v in (*ev.frames.items(), *ev.recorded.items()):
      saved[f"{mode}/{k}"] = torch.stack(v).cpu().numpy()
    table = row[f"Eval/{mode}/clips_table"]
    report[mode] = {
      "scalars": {k: _plain(v) for k, v in row.items() if not k.endswith("clips_table")},
      "clips": [{k: _plain(v) for k, v in zip(table.columns, r, strict=True)} for r in table.data],
    }
  # Same length for every mode: pad with the last state, not valid.
  steps = max(saved[f"{m}/valid"].shape[0] for m in modes)
  for k, v in saved.items():
    if len(v) < steps:
      pad = np.repeat(v[-1:], steps - len(v), axis=0)
      if k.endswith("/valid"):
        pad[:] = False
      saved[k] = np.concatenate([v, pad])
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out / "rollout.npz", dt=ev.dt, robot_adr=ev.robot_adr, object_adr=ev.object_adr, **saved)
  mujoco.mj_saveModel(mjm, str(out / "scene.mjb"), None)
  inp = ev.inputs
  meta = {
    "student": str(Path(args.student).resolve()),
    "iteration": int(payload["iteration"]),
    "teacher": teacher,
    "train_lib": args.train_lib,
    "eval_lib": args.eval_lib,
    "slots": list(STANDARD_STEPS),
    "vr_points": [inp.body_names[i] for i in (inp.head, *inp.hands)],
    "kf_bodies": [inp.body_names[i] for i in ev.kf_index],
    "feet": list(FOOT_BODIES),
    "modes": report,
  }
  (out / "eval.json").write_text(json.dumps(meta, indent=1))
  print(f"saved {out}")


# ---------------------------------------------------------------- bundle


def bundle(args) -> None:
  """Cut the chosen clips out of a rollout: per mode the robot's root, joints, object
  pose, body positions (from the simulator's own model, to check the renderer),
  errors, VR points and keyframes; the reference once (the same in every mode)."""
  import mujoco

  out, dst = Path(args.out), Path(args.bundle)
  (dst / "clips").mkdir(parents=True, exist_ok=True)
  ev = json.loads((out / "eval.json").read_text())
  modes = list(ev["modes"])
  z = dict(np.load(out / "rollout.npz"))
  model = mujoco.MjModel.from_binary_path(str(out / "scene.mjb"))
  data = mujoco.MjData(model)
  ra, oa = int(z["robot_adr"]), int(z["object_adr"])
  root = next(int(model.jnt_bodyid[j]) for j in range(model.njnt) if model.jnt_qposadr[j] == ra)
  bodies = [b for b in range(model.nbody) if model.body_rootid[b] == root]
  hinges = [
    j for j in range(model.njnt)
    if model.body_rootid[model.jnt_bodyid[j]] == root and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]  # fmt: skip
  jadr = [int(model.jnt_qposadr[j]) for j in hinges]
  names = {
    "joint_names": [model.joint(j).name.split("/")[-1] for j in hinges],
    "body_names": [model.body(b).name.split("/")[-1] for b in bodies],
  }

  def pose(prefix: str, q: np.ndarray) -> dict:
    xpos = np.empty((len(q), len(bodies), 3))
    for i, row in enumerate(q):
      data.qpos[:] = row
      mujoco.mj_kinematics(model, data)
      xpos[i] = data.xpos[bodies]
    return {
      f"{prefix}root_pos": q[:, ra : ra + 3], f"{prefix}root_quat": q[:, ra + 3 : ra + 7],
      f"{prefix}joint_pos": q[:, jadr], f"{prefix}object_pos": q[:, oa : oa + 3],
      f"{prefix}object_quat": q[:, oa + 3 : oa + 7], f"{prefix}body_pos": xpos,
    }  # fmt: skip

  lib = Path(ev["eval_lib"]) / "hoi"
  variants = {v["name"]: v for v in json.loads((lib / "variants.json").read_text())["variants"]}
  clips = {m: ev["modes"][m]["clips"] for m in modes}
  picks = R.choose(clips[args.select], args.per_type, args.passes, args.seed)
  index, objects = [], {}
  for order, c in enumerate(picks):
    base = clips[args.select][c]
    valid = np.stack([z[f"{m}/valid"][:, c] for m in modes])  # (M, T)
    frames = np.nonzero(valid.any(0))[0]
    vf = valid[:, frames]
    src = vf.argmax(0)  # the reference is the same in every mode: take it from a valid one

    def ref(key: str, src=src, frames=frames, c=c) -> np.ndarray:
      return np.stack([z[f"{modes[s]}/{key}"][f, c] for s, f in zip(src, frames, strict=True)])

    rec = pose("ref_", ref("ref_qpos").astype(np.float64))
    rec |= {k: ref(k) for k in ("ref_hand_contact", "ref_time_s", "vr_ref")}
    for mi, m in enumerate(modes):
      v = vf[mi]
      # After a divergence a mode holds its last valid state.
      rows = frames[np.maximum.accumulate(np.where(v, np.arange(len(frames)), 0))]
      rec |= pose(f"{m}/", z[f"{m}/qpos"][rows, c].astype(np.float64))
      rec[f"{m}/valid"] = v
      for k in (*ERRORS, "vr_sim", "kf_body", "kf_pelvis_quat", "kf_object", "kf_valid", "kf_remaining_s"):
        rec[f"{m}/{k}"] = z[f"{m}/{k}"][rows, c]
    dataset = base["clip"].split(":")[0]
    variant = f"{base['type']}_{dataset}"
    if variant not in variants:
      raise SystemExit(f"{base['clip']}: no variant {variant} in {lib / 'variants.json'}")
    if variant not in objects:
      verts = np.load(lib / "objects" / variant / "verts.npy")
      objects[variant] = {"type": base["type"], "dataset": dataset, "extent": (verts.max(0) - verts.min(0)).tolist()}
    tag = "pass" if base["body_and_object_pose_pass"] else "fail"
    name = f"{order + 1:02d}_{base['type']}_{tag}_{base['clip'].split('/')[-1].split(':')[-1]}"
    np.savez_compressed(dst / "clips" / f"{name}.npz", dt=z["dt"], **names, **rec)
    index.append({
      "name": name, "frames": len(frames), "clip": base["clip"], "type": base["type"], "kind": base["kind"],
      "seconds": base["seconds"], "variant": variant,
      "verdicts": {m: {k: clips[m][c].get(k) for k in VERDICT_KEYS} for m in modes},
    })  # fmt: skip
  meta = {k: ev[k] for k in ("student", "iteration", "teacher", "eval_lib", "slots", "vr_points", "kf_bodies")}
  meta |= {
    "label": args.label, "select": args.select, "modes": modes, "objects": objects, "clips": index,
    "scalars": {m: {k: v for k, v in ev["modes"][m]["scalars"].items() if "/all/" in k} for m in modes},
  }  # fmt: skip
  (dst / "index.json").write_text(json.dumps(meta, indent=1))
  print(f"bundled {len(index)} clips into {dst}")


# ---------------------------------------------------------------- local render

PW, PH = 640, 640  # one mode's panel
TOP, TITLE_H, FOOT_H = 52, 40, 62
CANVAS = (3 * PW, TOP + TITLE_H + PH + FOOT_H)
GHOST_RGBA = (0.30, 0.62, 1.0, 0.32)  # the reference
VR_RGB = ((1.0, 0.84, 0.25), (1.0, 0.42, 0.82), (0.38, 0.95, 0.56))  # head, left hand, right hand
VR_NAMES = ("yellow head", "pink L hand", "green R hand")
KF_RGB = (1.0, 0.84, 0.25)
X264 = ("libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p")
MODE_TITLE = {"dense": "DENSE", "vr3pt": "VR 3-POINT", "planner": "PLANNER"}


def _encoder(out: Path, fps: float):
  return subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CANVAS[0]}x{CANVAS[1]}",
     "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", *X264, "-movflags", "+faststart", str(out)],
    stdin=subprocess.PIPE,
  )  # fmt: skip


def _object_scale(objects: Path, info: dict) -> float:
  """The OMOMO mesh's scale for this variant, checked against the library's geometry
  (its collision hulls bulge out by up to a few percent)."""
  scale = DATASET_SCALE[info["dataset"]]
  v = np.array(
    [[float(x) for x in line.split()[1:4]] for line in (objects / f"{info['type']}.obj").open() if line.startswith("v ")]
  )
  ratio = np.asarray(info["extent"]) / ((v.max(0) - v.min(0)) * scale)
  if not (0.97 <= ratio.min() and ratio.max() <= 1.08):
    raise SystemExit(f"{info['type']} ({info['dataset']}): mesh x {scale} vs library extent ratio {ratio.round(3)}")
  return scale


def _camera_track(z, modes) -> tuple[np.ndarray, np.ndarray]:
  """One camera for all panels: centre and distance over the reference and every
  mode's robot and object, smoothed."""
  pts = np.concatenate(
    [z["ref_body_pos"], z["ref_object_pos"][:, None]]
    + [z[f"{m}/body_pos"] for m in modes]
    + [z[f"{m}/object_pos"][:, None] for m in modes],
    axis=1,
  )
  lo, hi = pts.min(1), pts.max(1)
  centre = (lo + hi) / 2
  dist = np.clip(np.maximum((hi - lo)[:, :2].max(1) * 1.8, (hi - lo)[:, 2] * 1.5), 2.5, 6.5)
  for i in range(1, len(centre)):
    centre[i] = centre[i - 1] * 0.85 + centre[i] * 0.15
    dist[i] = max(dist[i], dist[i - 1] * 0.98)
  return centre, dist


def _add(scene, kind, size, pos, rgba):
  import mujoco

  if scene.ngeom >= scene.maxgeom:
    return None
  g = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    g, kind, np.asarray(size, np.float64), np.asarray(pos, np.float64), np.eye(3).flatten(), np.asarray(rgba, np.float32)
  )
  scene.ngeom += 1
  return g


def _segment(scene, a, b, width, rgba, kind=None):
  import mujoco

  kind = mujoco.mjtGeom.mjGEOM_CAPSULE if kind is None else kind
  g = _add(scene, kind, (0, 0, 0), (0, 0, 0), rgba)
  if g is not None:
    mujoco.mjv_connector(g, kind, width, np.asarray(a, np.float64), np.asarray(b, np.float64))


def _sphere(scene, p, r, rgba):
  import mujoco

  _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, (r, r, r), p, rgba)


def _vr_split(window_s: float, slots, dt: float) -> tuple[int, int]:
  """Frames of the path drawn before and after now: the student's horizon (its last
  slot) ahead, the rest of the window behind."""
  total, ahead = round(window_s / dt), max(slots)
  return max(0, total - ahead), min(total, ahead)


def _draw_vr(scene, z, i, slots, window: tuple[int, int]) -> None:
  """Reference paths of the head and hands over a time window (``_vr_split``: the past
  faint, the student's horizon bright), its seven target slots (dots) and the robot's
  own points (white)."""
  path = z["vr_ref"]
  n = len(path)
  behind, ahead = window
  for p, rgb in enumerate(VR_RGB):
    for j in range(max(0, i - behind), min(i, n - 1)):
      _segment(scene, path[j, p], path[j + 1, p], 0.006, (*rgb, 0.45))
    for j in range(i, min(n - 1, i + ahead)):
      _segment(scene, path[j, p], path[j + 1, p], 0.009, (*rgb, 1.0))
    # The next observation reads frame (scored frame - 1) + slot.
    for s in slots:
      _sphere(scene, path[min(n - 1, max(0, i - 1 + s)), p], 0.015, (*rgb, 1.0))
    _sphere(scene, z["vr3pt/vr_sim"][i, p], 0.026, (1.0, 1.0, 1.0, 1.0))


def _draw_keyframes(scene, z, i) -> None:
  """Planner keyframes: pelvis (with a heading arrow), hands and feet joined to the
  pelvis, the object's origin; the current one bright, past ones faint."""
  import mujoco

  body, quat = z["planner/kf_body"][i], z["planner/kf_pelvis_quat"][i]
  obj, valid = z["planner/kf_object"][i], z["planner/kf_valid"][i]
  for k in reversed(range(len(valid))):
    if not valid[k]:
      continue
    a, r = (1.0, 1.0) if k == 0 else (0.35, 0.7)
    pelvis, *limbs = body[k]
    _sphere(scene, pelvis, 0.045 * r, (*KF_RGB, a))
    for p in limbs:
      _sphere(scene, p, 0.032 * r, (*KF_RGB, a))
      _segment(scene, pelvis, p, 0.007 * r, (*KF_RGB, 0.6 * a))
    w, x, y, zq = quat[k]
    yaw = np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
    tip = pelvis + 0.32 * r * np.array([np.cos(yaw), np.sin(yaw), 0.0])
    _segment(scene, pelvis, tip, 0.022 * r, (*KF_RGB, a), mujoco.mjtGeom.mjGEOM_ARROW)
    _sphere(scene, obj[k, :3], 0.03 * r, (*KF_RGB, a))


def _fit(draw, text, fonts, sizes, room):
  return next((s for s in sizes if draw.textlength(text, font=fonts[s]) <= room), sizes[-1])


def render_clip(
  urdf: Path, bundle_dir: Path, objects: Path, meta: dict, clip: dict, number: int, out: Path, simplify: float = 0.0,
  ref_overlay: tuple[str, ...] = ("dense",), vr_window: float = 1.0,
) -> dict:
  import mujoco
  from PIL import Image, ImageDraw

  modes, slots, total = meta["modes"], meta["slots"], len(meta["clips"])
  z = dict(np.load(bundle_dir / "clips" / f"{clip['name']}.npz"))
  n, dt = len(z["ref_time_s"]), float(z["dt"])
  window = _vr_split(vr_window, slots, dt)
  kf_n = z["planner/kf_valid"].shape[1] if "planner" in modes else 0
  info = meta["objects"][clip["variant"]]
  model = R.build_scene(urdf, objects / f"{clip['type']}.obj", PW, PH, _object_scale(objects, info), kf_n, simplify)
  data = mujoco.MjData(model)

  def jadr(name: str) -> int:
    return int(model.jnt_qposadr[model.joint(name).id])

  joints = {side: [jadr(f"{side}/{j}") for j in z["joint_names"]] for side in ("sim", "ref")}
  roots = {side: jadr(f"{side}/root") for side in ("sim", "ref")}
  objs = {side: jadr(f"{side}/object_root") for side in ("sim", "ref")}
  kf_adr = [jadr(f"kf{k}/object_root") for k in range(kf_n)]
  kf_geoms = [np.nonzero(model.geom_bodyid == model.body(f"kf{k}/object").id)[0] for k in range(kf_n)]
  check = {side: [model.body(f"{side}/{b}").id for b in z["body_names"]] for side in ("sim", "ref")}
  ref_geoms = np.nonzero(model.geom_group == 2)[0]
  hand_geoms = [
    [g for g in ref_geoms if model.body(model.geom_bodyid[g]).name.split("/")[-1] in R.HAND_LINKS[2 * s : 2 * s + 2]]
    for s in (0, 1)
  ]
  centre, dist = _camera_track(z, modes)
  cam = mujoco.MjvCamera()
  cam.type, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, 135.0, -19.0
  options = {}
  for m in modes:
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[[0, 3, *([2] if m in ref_overlay else []), *([4] if m == "planner" else [])]] = 1
    options[m] = opt
  renderer = mujoco.Renderer(model, height=PH, width=PW, max_geom=8000)
  fonts = R._fonts()
  verdict = {}
  for m in modes:
    v = clip["verdicts"][m]
    ok = bool(v["body_and_object_pose_pass"])
    text = "   ".join(f"{k} {'PASS' if v[key] else 'FAIL'}" for k, key in
                      (("Both", "body_and_object_pose_pass"), ("Body", "phc_pass"), ("Object", "object_pose_pass")))  # fmt: skip
    verdict[m] = (ok, text + f"   Fell {'YES' if v['fell'] else 'no'}", v["first_fail_s"])
  kind = "手接触" if clip["kind"] == "hand" else "脚接触"
  head = f"{number:02d}/{total}   {R.TYPE_ZH.get(clip['type'], '')} {clip['type']}   |   {kind}   |   {clip['name'].split('_', 3)[-1]}"
  t_end = float(z["ref_time_s"][-1])
  ff = _encoder(out, 1 / dt)
  fk_err = 0.0
  try:
    for i in range(n):
      frame = Image.new("RGB", CANVAS, R.BG)
      contact = z["ref_hand_contact"][i]
      for col, m in enumerate(modes):
        for side, prefix in (("sim", f"{m}/"), ("ref", "ref_")):
          data.qpos[roots[side] : roots[side] + 3] = z[f"{prefix}root_pos"][i]
          data.qpos[roots[side] + 3 : roots[side] + 7] = z[f"{prefix}root_quat"][i]
          data.qpos[joints[side]] = z[f"{prefix}joint_pos"][i]
          data.qpos[objs[side] : objs[side] + 3] = z[f"{prefix}object_pos"][i]
          data.qpos[objs[side] + 3 : objs[side] + 7] = z[f"{prefix}object_quat"][i]
        for k, adr in enumerate(kf_adr):
          shown = m == "planner" and bool(z["planner/kf_valid"][i, k])
          data.qpos[adr : adr + 7] = z["planner/kf_object"][i, k] if shown else (0, 0, -50, 1, 0, 0, 0)
          model.geom_rgba[kf_geoms[k]] = (*KF_RGB, 0.42 if k == 0 else 0.16)
        mujoco.mj_kinematics(model, data)
        fk_err = max(
          fk_err,
          float(np.abs(data.xpos[check["sim"]] - z[f"{m}/body_pos"][i]).max()),
          float(np.abs(data.xpos[check["ref"]] - z["ref_body_pos"][i]).max()),
        )
        model.geom_rgba[ref_geoms] = GHOST_RGBA
        for s in (0, 1):
          if contact[s]:
            model.geom_rgba[hand_geoms[s], :3] = R.CONTACT_RGBA
        cam.lookat[:], cam.distance = centre[i], float(dist[i])
        renderer.update_scene(data, camera=cam, scene_option=options[m])
        if m == "vr3pt":
          _draw_vr(renderer.scene, z, i, slots, window)
        if m == "planner":
          _draw_keyframes(renderer.scene, z, i)
        frame.paste(Image.fromarray(renderer.render()), (col * PW, TOP + TITLE_H))
      draw = ImageDraw.Draw(frame)
      t = float(z["ref_time_s"][i])
      right = f"{meta['label']}   |   {t:.2f} / {t_end:.2f} s"
      size = _fit(draw, head, fonts, (24, 20, 18, 16), CANVAS[0] - 60 - draw.textlength(right, font=fonts[18]))
      draw.text((18, 10 + (24 - size) // 2), head, font=fonts[size], fill="#eff6ff")
      draw.text((CANVAS[0] - 18 - draw.textlength(right, font=fonts[18]), 13), right, font=fonts[18], fill=R.TEXT)
      for col, m in enumerate(modes):
        x = col * PW
        ok, text, first = verdict[m]
        draw.text((x + 14, TOP + 2), MODE_TITLE.get(m, m), font=fonts[20], fill="#eff6ff")
        tx = x + 14 + draw.textlength(MODE_TITLE.get(m, m), font=fonts[20]) + 16
        draw.text((tx, TOP + 6), text, font=fonts[_fit(draw, text, fonts, (16, 14), x + PW - 10 - tx)], fill=R.OK_C if ok else R.BAD_C)
        y = TOP + TITLE_H + PH + 6
        if not z[f"{m}/valid"][i]:
          now = "simulation diverged: holding the last state"
        else:
          now = (
            f"body {z[f'{m}/body_err_m'][i] * 100:.1f} cm   hands {z[f'{m}/left_hand_err_m'][i] * 100:.1f} / "
            f"{z[f'{m}/right_hand_err_m'][i] * 100:.1f} cm   object {z[f'{m}/object_pos_err_m'][i] * 100:.1f} cm "
            f"{z[f'{m}/object_ori_err_deg'][i]:.0f}°"
          )
        failed = first is not None and t >= first
        if failed:
          now += f"   failed at {first:.2f} s"
        draw.text((x + 14, y), now, font=fonts[_fit(draw, now, fonts, (16, 14), PW - 24)], fill=R.BAD_C if failed else R.TEXT)
        if m == "vr3pt":
          legend = (
            f"{', '.join(VR_NAMES)}: last {window[0] * dt:.1f} s faint, next {window[1] * dt:.1f} s bright; white = robot"
          )
        elif m == "planner":
          legend = f"yellow = keyframe in {float(z['planner/kf_remaining_s'][i]):.2f} s, faint = past keyframes"
        elif m in ref_overlay:
          legend = "blue = reference   |   red hands = reference in contact"
        else:
          legend = ""
        draw.text((x + 14, y + 26), legend, font=fonts[_fit(draw, legend, fonts, (16, 14), PW - 24)], fill=R.DIM)
      for x in (PW, 2 * PW):
        draw.line((x, TOP, x, CANVAS[1]), fill="#516377", width=2)
      ff.stdin.write(np.asarray(frame).tobytes())
      if i in (0, n // 2, n - 1):
        frame.save(out.with_name(f"{out.stem}_{i:04d}.jpg"), quality=92)
  finally:
    renderer.close()
    ff.stdin.close()
    if ff.wait():
      raise RuntimeError(f"ffmpeg failed on {out}")
  return {"video": out.name, "frames": n, "fps": 1 / dt, "fk_max_error_m": fk_err}


def title_card(
  meta: dict, out: Path, fps: float, seconds: float = 4.0, ref_overlay: tuple[str, ...] = ("dense",), vr_window: float = 1.0
) -> None:
  from PIL import Image, ImageDraw

  fonts = R._fonts()
  dt = 1 / fps
  behind, ahead = _vr_split(vr_window, meta["slots"], dt)
  frame = Image.new("RGB", CANVAS, R.BG)
  draw = ImageDraw.Draw(frame)
  lines = [
    (f"{meta['label']}: held-out eval replay, modes side by side", 28, "#eff6ff"),
    ("", 16, R.TEXT),
  ]
  for m in meta["modes"]:
    s = meta["scalars"][m]
    clips = s[f"Eval/{m}/all/clips"] - s.get(f"Eval/{m}/all/unscored_clips", 0.0)
    both = s[f"Eval/{m}/all/body_and_object_pose_pass_rate"]
    lines.append((
      f"{MODE_TITLE.get(m, m):12s} both pass {both * clips:.0f}/{clips:.0f}   body {s[f'Eval/{m}/all/phc_pass_rate']:.2f}"
      f"   object {s[f'Eval/{m}/all/object_pose_pass_rate']:.2f}   fell {s[f'Eval/{m}/all/fell_rate']:.2f}", 20, R.TEXT,
    ))  # fmt: skip
  per = {}
  for c in meta["clips"]:
    per.setdefault(c["type"], []).append(c)
  n_pass = sum(c["verdicts"][meta["select"]]["body_and_object_pose_pass"] for c in meta["clips"])
  lines += [
    ("", 16, R.TEXT),
    (f"{len(meta['clips'])} clips, {len(per)} objects x {max(len(v) for v in per.values())}, chosen by the "
     f"{meta['select']} verdict: {n_pass} pass, {len(meta['clips']) - n_pass} fail (each panel shows its own verdict)", 18, R.TEXT),
    (f"{', '.join(ref_overlay)}: blue ghost = reference (hands red while it labels contact); orange = simulated object",
     18, R.DIM),
    (f"vr3pt: reference paths of head / hands over {vr_window:g} s (last {behind * dt:.1f} s faint, next {ahead * dt:.1f} s "
     "bright), dots = the 7 target slots, white = robot", 18, R.DIM),
    ("planner: yellow = current keyframe (pelvis + heading, hands, feet, object), faint = past keyframes", 18, R.DIM),
    (f"student {meta['student']}", 14, R.DIM),
  ]  # fmt: skip
  y = 150
  for text, size, color in lines:
    draw.text((80, y), text, font=fonts[size], fill=color)
    y += size + 16
  ff = _encoder(out, fps)
  try:
    raw = np.asarray(frame).tobytes()
    for _ in range(round(seconds * fps)):
      ff.stdin.write(raw)
  finally:
    ff.stdin.close()
    if ff.wait():
      raise RuntimeError(f"ffmpeg failed on {out}")


def render(args) -> None:
  bundle_dir, out = Path(args.bundle), Path(args.videos)
  out.mkdir(parents=True, exist_ok=True)
  meta = json.loads((bundle_dir / "index.json").read_text(encoding="utf-8"))
  clips = meta["clips"]
  overlay = tuple(filter(None, args.ref_overlay.split(",")))
  if args.jobs > 1 and args.shard is None:
    procs = [
      subprocess.Popen([sys.executable, __file__, "render", "--bundle", args.bundle, "--videos", args.videos,
                        "--urdf", args.urdf, "--objects", args.objects, "--shard", str(k), "--jobs", str(args.jobs),
                        "--simplify", str(args.simplify), "--ref-overlay", args.ref_overlay, "--vr-window", str(args.vr_window)])
      for k in range(args.jobs)
    ]  # fmt: skip
    if any(p.wait() for p in procs):
      raise SystemExit("a render shard failed")
  else:
    for k, clip in enumerate(clips):
      if args.shard is not None and k % args.jobs != args.shard:
        continue
      t0 = time.time()
      done = render_clip(
        Path(args.urdf), bundle_dir, Path(args.objects), meta, clip, k + 1, out / f"{clip['name']}.mp4", args.simplify,
        overlay, args.vr_window,
      )
      row = {"name": clip["name"], **done, "render_s": time.time() - t0}
      if row["fk_max_error_m"] > args.fk_tol:
        raise SystemExit(f"{clip['name']}: renderer kinematics off by {row['fk_max_error_m']:.4f} m")
      (out / f"{clip['name']}.render.json").write_text(json.dumps(row, indent=1))
      print(f"{clip['name']}: {row['frames']} frames in {row['render_s']:.0f} s, kinematics within "
            f"{row['fk_max_error_m'] * 1000:.2f} mm", flush=True)  # fmt: skip
    if args.shard is not None:
      return
  fps = {json.loads((out / f"{c['name']}.render.json").read_text())["fps"] for c in clips}
  if len(fps) != 1:
    raise SystemExit(f"clips differ in frame rate: {fps}")
  title_card(meta, out / "00_title.mp4", fps.pop(), ref_overlay=overlay, vr_window=args.vr_window)
  (out / "concat.txt").write_text(
    "".join(f"file '{name}'\n" for name in ["00_title.mp4", *(f"{c['name']}.mp4" for c in clips)])
  )
  name = args.name or "all.mp4"
  subprocess.run(
    ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy",
     "-movflags", "+faststart", name],
    cwd=out, check=True,
  )  # fmt: skip
  print(f"wrote {out / name}")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  r = sub.add_parser("rollout")
  r.add_argument("--student", required=True, help="a saved student.pt")
  r.add_argument("--train-lib", required=True, help="the training library (the teacher's context env)")
  r.add_argument("--eval-lib", required=True)
  r.add_argument("--teacher", help="teacher checkpoint directory (default: the one student.pt names)")
  r.add_argument("--modes", default="dense,vr3pt,planner")
  r.add_argument("--num-envs", type=int, default=128, help="training-env worlds (only for the teacher's context)")
  r.add_argument("--out", required=True)
  b = sub.add_parser("bundle")
  b.add_argument("--out", required=True, help="the rollout's output directory")
  b.add_argument("--bundle", required=True)
  b.add_argument("--label", default="", help="shown on every video, e.g. the checkpoint")
  b.add_argument("--select", default="dense", help="the mode whose verdicts choose the clips")
  b.add_argument("--per-type", type=int, default=5)
  b.add_argument("--passes", type=int, default=2)
  b.add_argument("--seed", type=int, default=42)
  v = sub.add_parser("render")
  v.add_argument("--bundle", required=True)
  v.add_argument("--videos", required=True, help="output directory")
  v.add_argument("--urdf", required=True, help="G1 29-DoF URDF with meshes/ next to it")
  v.add_argument("--objects", required=True, help="dir with <type>.obj, the unscaled OMOMO meshes")
  v.add_argument("--jobs", type=int, default=1, help="render processes")
  v.add_argument("--shard", type=int, help=argparse.SUPPRESS)
  v.add_argument("--name", help="the concatenated video's file name (default all.mp4)")
  v.add_argument("--fk-tol", type=float, default=0.005, help="max body position mismatch (m)")
  v.add_argument(
    "--simplify", type=float, default=0.005,
    help="merge robot mesh vertices on a grid of this many metres (0: full meshes; ~3x faster on a slow GPU)",
  )  # fmt: skip
  v.add_argument("--ref-overlay", default="dense", help="modes whose panel shows the reference ghost (comma list)")
  v.add_argument("--vr-window", type=float, default=1.0, help="seconds of the vr3pt paths shown: the past, then the next 0.5 s")
  args = ap.parse_args()
  {"rollout": rollout, "bundle": bundle, "render": render}[args.cmd](args)


if __name__ == "__main__":
  main()
