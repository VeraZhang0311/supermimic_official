"""Check the depth student's simulated head camera against MuJoCo itself.

The teacher plays a few worlds of a library; every ``--every`` steps, for each world, the
camera's clean view (``HeadCamera.view``: candidates in the frustum and range, with a clear
MuJoCo-warp ray) is compared with

  1. CPU ``mj_ray`` from the same camera pose over the same geoms (groups 0 and 3, the
     torso excluded): agreement of the ray test per in-view candidate;
  2. a depth and segmentation image rendered at the camera pose (``--width`` x ``--height``,
     vertical field of view ``DepthCfg.fov_deg[1]``, the renderer's default geom groups:
     the robot's visual meshes, the object's hulls): a visible candidate should project
     onto an object pixel at its own depth; a hidden in-view candidate should not.

Writes ``summary.json`` and, for the first ``--images`` samples, an overlay PNG (the
rendered colour image, visible candidates green, camera-facing but hidden ones red).

  MUJOCO_GL=egl python tools/hoi/check_depth_view.py --library <lib> --teacher <ckpt> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--library", required=True)
  ap.add_argument("--teacher", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--worlds", type=int, default=8)
  ap.add_argument("--steps", type=int, default=300)
  ap.add_argument("--every", type=int, default=20)
  ap.add_argument("--images", type=int, default=24)
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=360)
  ap.add_argument("--depth_tol", type=float, default=0.02)
  args = ap.parse_args()

  from mjlab.utils.lab_api.math import quat_apply

  from supermimic.student.condition import StudentInputsCfg
  from supermimic.student.dagger import DaggerCfg, DaggerRunner
  from supermimic.student.teacher import TeacherCfg

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = DaggerCfg(
    train_library=args.library, eval_library=None, teacher=TeacherCfg(checkpoint=args.teacher),
    num_envs=args.worlds, sampling="uniform", inputs=StudentInputsCfg(keyframe_history=0, noise=False),
  )  # fmt: skip
  runner = DaggerRunner(cfg, device)
  env, raw, cam = runner.env, runner.raw, runner.inputs.camera
  dc = cam.cfg
  mjm = raw.sim.mj_model
  mjd = mujoco.MjData(mjm)
  torso = int(cam.robot.indexing.body_ids[cam.torso])
  obj_body = int(runner.cmd.object.indexing.body_ids[0])
  groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
  geomid = np.zeros(1, dtype=np.int32)
  # The rays skip the camera's own body; the images hide its geoms too, after measuring
  # how much of the view they would take.
  torso_geoms = np.flatnonzero(mjm.geom_bodyid == torso)
  torso_groups = mjm.geom_group[torso_geoms].copy()

  renderer = None
  try:
    mjm.vis.global_.fovy = dc.fov_deg[1]
    mjm.stat.extent = 1.0  # the clip planes scale with it, and the hulls parked 1 km away put it at ~1000
    renderer = mujoco.Renderer(mjm, args.height, args.width)
  except Exception as e:  # no GL context on this node
    print(f"[WARN] no renderer ({e}); ray checks only", flush=True)
  th = math.tan(math.radians(dc.fov_deg[1]) / 2) * args.width / args.height  # the image's horizontal half-tangent
  tv = math.tan(math.radians(dc.fov_deg[1]) / 2)
  print(f"[INFO] rendered horizontal FOV {2 * math.degrees(math.atan(th)):.1f} deg (camera {dc.fov_deg[0]})", flush=True)

  stats = {k: 0 for k in ("samples", "in_view", "warp_clear", "cpu_clear", "agree", "back_facing_clear", "img_pixels", "img_torso_pixels", "img_visible", "img_visible_on_object",
                          "img_hidden", "img_hidden_on_object", "img_object_pixels", "img_object_pixels_near_visible")}  # fmt: skip
  per_sample = []
  obs = env.get_observations()
  qpos = raw.sim.data.qpos
  geom_pos = raw.sim.model.geom_pos  # per world: each world unparks its own object variant
  images = 0
  for step in range(args.steps):
    runner.inputs.observe()
    if step % args.every == 0:
      cam_pos, cam_quat, world, _, seen, clear = cam.view()
      obj = runner.cmd.object.data
      normal = cam.normals[runner.cmd.world_variant]
      normal = quat_apply(obj.root_link_quat_w.unsqueeze(1).expand(-1, normal.shape[1], -1), normal)
      facing = (normal * (cam_pos.unsqueeze(1) - world)).sum(-1) > 0
      cam_pos, cam_quat, world, seen, clear, facing = (x.cpu() for x in (cam_pos, cam_quat, world, seen, clear, facing))
      for i in range(args.worlds):
        mjd.qpos[:] = qpos[i].cpu().numpy()
        mjm.geom_pos[:] = geom_pos[i].cpu().numpy()
        mujoco.mj_forward(mjm, mjd)
        idx = torch.nonzero(seen[i]).flatten()
        p0 = cam_pos[i].double().numpy()
        cpu = np.zeros(len(idx), dtype=bool)
        for j, k in enumerate(idx.tolist()):
          d = world[i, k].double().numpy() - p0
          length = float(np.linalg.norm(d))
          hit = mujoco.mj_ray(mjm, mjd, p0, d / length, groups, 1, torso, geomid)
          cpu[j] = hit < 0 or hit >= length - dc.ray_tolerance
        warp, front = clear[i, idx].numpy(), facing[i, idx].numpy()
        stats["back_facing_clear"] += int((cpu & ~front).sum())  # thin parts: within the ray tolerance
        cpu &= front
        stats["samples"] += 1
        stats["in_view"] += len(idx)
        stats["warp_clear"] += int(warp.sum())
        stats["cpu_clear"] += int(cpu.sum())
        stats["agree"] += int((warp == cpu).sum())
        row = {"step": step, "world": i, "in_view": len(idx), "warp_clear": int(warp.sum()), "cpu_clear": int(cpu.sum())}
        if renderer is not None and len(idx):
          f = _rotate(cam_quat[i], (1.0, 0.0, 0.0))
          vcam = mujoco.MjvCamera()
          vcam.type = mujoco.mjtCamera.mjCAMERA_FREE
          vcam.lookat[:] = p0 + f
          vcam.distance = 1.0
          vcam.azimuth = math.degrees(math.atan2(f[1], f[0]))
          vcam.elevation = math.degrees(math.asin(max(-1.0, min(1.0, f[2]))))
          renderer.enable_segmentation_rendering()
          mjm.geom_group[torso_geoms] = torso_groups
          renderer.update_scene(mjd, camera=vcam)
          seg = renderer.render()
          own = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], torso_geoms)
          stats["img_pixels"] += own.size
          stats["img_torso_pixels"] += int(own.sum())
          renderer.disable_segmentation_rendering()
          mjm.geom_group[torso_geoms] = 5  # not drawn
          renderer.update_scene(mjd, camera=vcam)
          rgb = renderer.render().copy()
          renderer.enable_depth_rendering()
          depth = renderer.render().copy()
          renderer.disable_depth_rendering()
          renderer.enable_segmentation_rendering()
          seg = renderer.render().copy()
          renderer.disable_segmentation_rendering()
          on_obj = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
          on_obj &= mjm.geom_bodyid[np.clip(seg[..., 0], 0, mjm.ngeom - 1)] == obj_body
          # The free camera has no roll (its up axis lies in the plane of the forward axis
          # and world z), unlike the torso-mounted one: project in the free camera's frame.
          left = np.cross((0.0, 0.0, 1.0), f)
          left /= np.linalg.norm(left)
          up = np.cross(f, left)
          rel = world[i, idx].double().numpy() - p0
          lp = np.stack([rel @ f, rel @ left, rel @ up], 1)
          u = np.round(args.width / 2 - lp[:, 1] / lp[:, 0] * (args.width / 2) / th).astype(int)
          v = np.round(args.height / 2 - lp[:, 2] / lp[:, 0] * (args.height / 2) / tv).astype(int)
          inside = (u >= 0) & (u < args.width) & (v >= 0) & (v < args.height)
          uu, vv = np.clip(u, 0, args.width - 1), np.clip(v, 0, args.height - 1)
          match = inside & on_obj[vv, uu] & (np.abs(depth[vv, uu] - lp[:, 0]) < args.depth_tol)
          vis = warp
          stats["img_visible"] += int((vis & inside).sum())
          stats["img_visible_on_object"] += int((vis & match).sum())
          stats["img_hidden"] += int((~vis & inside).sum())
          stats["img_hidden_on_object"] += int((~vis & match).sum())
          # Coverage: object pixels within 3 px of a projected visible candidate.
          obj_px = np.argwhere(on_obj)
          stats["img_object_pixels"] += len(obj_px)
          if len(obj_px) and vis.any():
            pts = np.stack([vv[vis & inside], uu[vis & inside]], 1)
            near = np.zeros(on_obj.shape, dtype=bool)
            for dv in range(-3, 4):
              for du in range(-3, 4):
                near[np.clip(pts[:, 0] + dv, 0, args.height - 1), np.clip(pts[:, 1] + du, 0, args.width - 1)] = True
            stats["img_object_pixels_near_visible"] += int(near[on_obj].sum())
          row.update(
            img_visible=int((vis & inside).sum()), img_visible_on_object=int((vis & match).sum()),
            img_hidden=int((~vis & inside).sum()), img_hidden_on_object=int((~vis & match).sum()),
            object_pixels=int(on_obj.sum()),
          )  # fmt: skip
          if images < args.images:
            _overlay(rgb, on_obj, uu[vis & inside], vv[vis & inside], uu[~vis & front & inside], vv[~vis & front & inside],
                     out / f"view_s{step:04d}_w{i:02d}.png")  # fmt: skip
            images += 1
        per_sample.append(row)
    action = runner.teacher.act(obs)
    obs, *_ = env.step(action)

  r = lambda a, b: stats[a] / max(stats[b], 1)  # noqa: E731
  summary = {
    **stats,
    "ray_agreement": r("agree", "in_view"),
    "warp_clear_share": r("warp_clear", "in_view"),
    "cpu_clear_share": r("cpu_clear", "in_view"),
    "visible_on_object_share": r("img_visible_on_object", "img_visible"),
    "torso_pixel_share": r("img_torso_pixels", "img_pixels"),
    "hidden_on_object_share": r("img_hidden_on_object", "img_hidden"),
    "object_pixels_covered_share": r("img_object_pixels_near_visible", "img_object_pixels"),
    "samples_detail": per_sample,
  }
  (out / "summary.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps({k: v for k, v in summary.items() if k != "samples_detail"}, indent=1), flush=True)


def _rotate(q: torch.Tensor, v) -> np.ndarray:
  w, x, y, z = (float(c) for c in q)
  r = np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])  # fmt: skip
  return r @ np.asarray(v, dtype=float)


def _overlay(rgb, on_obj, gu, gv, ru, rv, path: Path) -> None:
  from PIL import Image

  img = rgb.astype(np.float32)
  img[on_obj] = 0.6 * img[on_obj] + 0.4 * np.array([255, 160, 40])
  img = img.astype(np.uint8)
  for us, vs, colour in ((gu, gv, (0, 255, 0)), (ru, rv, (255, 0, 0))):
    for u, v in zip(us, vs, strict=True):
      img[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2] = colour
  Image.fromarray(img).save(path)


if __name__ == "__main__":
  main()
