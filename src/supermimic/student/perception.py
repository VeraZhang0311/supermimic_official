"""The depth student's view of the object: the G1 head camera, simulated.

The real pipeline this stands in for (decided 2026-12-22): the head D435's colour image
is segmented (SAM3, off board), the depth aligned to colour is back-projected inside
the mask, moved into the torso frame with the camera's fixed extrinsic, and thinned by
farthest-point sampling (FPS) to ``cloud_points``. No object pose, mesh or tracker: the
policy sees only what the camera sees.

In simulation, per world and control step:

  candidates  ``candidates`` FPS points on the object's surface (the union of its
              collision hulls without the seams between them, ``shape.library_shape_bank``
              with ``outer``), placed by the object's true pose.
  view        inside the colour camera's frustum (``fov_deg``, nominal D435 RGB; the
              depth is aligned to colour, so the colour field of view is the one that
              counts) and its depth range [``near``, ``far``] (depth along the optical
              axis, as the D435 reports it), and facing the camera (with the bank's
              normals: a back face of the closed surface is always hidden).
  occlusion   a ray from the camera to each candidate in view (MuJoCo-warp ``rays`` over
              the collision geoms, groups 0 and 3: robot capsules, hand and foot hulls,
              object hulls, floors; the torso, which holds the camera, is excluded)
              must first hit within ``ray_tolerance`` of the candidate itself. Only
              those rays are cast, packed per world.
  noise       (training only) depth error along the ray, sigma = a + b z^2 per episode
              scale; dropout of a per-frame share of the points; segmentation leakage
              (with ``leak_probability`` a few points around a hand that is within
              ``leak_hand_m`` of the object); a whole frame lost now and then; a
              per-episode camera extrinsic error.
  frame       FPS of the visible points to ``cloud_points`` (the first
              ``history_points`` of them are themselves an FPS of that many). A frame
              with fewer than ``min_points`` points is lost (the segmenter lost the
              object): the last good ones stay, ageing.
  timing      frames are taken at ``rate_hz`` (a per-episode phase in training) and
              become usable ``latency_steps`` control steps later (a per-episode draw
              in training, ``eval_latency_steps`` in evaluation). A new episode starts
              with a frame of its first state, usable at once with its latency's age.

The observation is the newest usable frame in full and the ``history_frames`` newest
ones as ``history_points`` each, all moved into the current torso heading frame by the
robot's own motion (no object tracking), with their ages. In training that motion is
off by an odometry error that grows with the frame's age (a direction drawn per frame
at capture, ``odom_pos`` m/s and ``odom_yaw`` rad/s along it), and every point by the
episode's extrinsic error.

Camera extrinsic: unitree_ros ``g1_description/g1_29dof_rev_1_0.urdf``, ``d435_joint``
on torso_link (checked 2026-12-22); x is the optical axis, y left, z up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_inv, quat_mul

from supermimic.student import model as M

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

D435_POS = (0.0576235, 0.01753, 0.42987)
"""Camera position on torso_link (m)."""
D435_PITCH = 0.8307767239493009
"""Camera pitch about torso y (rad): the optical axis points 47.6 deg down."""
HAND_OFFSET = (0.12, 0.0, 0.0)
"""The hand on wrist_yaw_link (as ``condition.HAND_OFFSET``), where leaked points gather."""


@dataclass
class DepthCfg:
  candidates: int = 1024
  cloud_points: int = 128
  history_frames: int = 6
  history_points: int = 32
  goal_points: int = 32
  """Points of the goal cloud: the first ones of the frame it was taken from (an FPS of their own)."""
  fov_deg: tuple[float, float] = (69.4, 42.5)
  """Horizontal, vertical field of view: nominal D435 colour (each unit +-3 deg)."""
  near: float = 0.28
  far: float = 3.0
  rate_hz: float = 30.0
  latency_steps: tuple[int, int] = (3, 6)
  """Training latency in control steps, drawn per episode (60-120 ms at 50 Hz)."""
  eval_latency_steps: int = 4
  min_points: int = 16
  ray_tolerance: float = 0.01
  buffer_frames: int = 12
  # training noise
  depth_sigma: tuple[float, float] = (0.001, 0.01)
  """sigma(z) = a + b z^2 (m): ~4 cm at 2 m (D435 < 2 % at 2 m)."""
  depth_sigma_scale: tuple[float, float] = (0.5, 1.5)
  dropout_max: float = 0.2
  frame_loss: float = 0.05
  leak_probability: float = 0.3
  leak_points: int = 6
  leak_hand_m: float = 0.15
  leak_sigma: float = 0.02
  extrinsic_pos: float = 0.01
  extrinsic_rot: float = 0.03
  odom_pos: float = 0.05
  odom_yaw: float = 0.05
  # the upper system's error of the object goal (``goal.GoalClouds``), per goal
  goal_shift: float = 0.05
  """m, per axis."""
  goal_turn: float = 0.1
  """rad, about the vertical."""
  lost_after_s: float = 0.2
  """The object counts as out of view when the newest usable frame is older than this (statistics only)."""


# ------------------------------------------------------------------- geometry


def camera_pose(torso_pos: torch.Tensor, torso_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """World pose (N, 3), (N, 4 wxyz) of the camera from torso_link's."""
  offset = torso_pos.new_tensor(D435_POS).expand_as(torso_pos)
  pitch = quat_from_angle_axis(
    torso_pos.new_full((torso_pos.shape[0],), D435_PITCH), torso_pos.new_tensor((0.0, 1.0, 0.0)).expand_as(torso_pos)
  )
  return torso_pos + quat_apply(torso_quat, offset), quat_mul(torso_quat, pitch)


def to_frame(pos: torch.Tensor, quat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
  """World ``points`` (N, ..., 3) in the frame at ``pos`` (N, 3), ``quat`` (N, 4)."""
  shape = (pos.shape[0],) + (1,) * (points.dim() - 2)
  rel = points - pos.view(*shape, 3)
  q = quat_inv(quat).view(*shape, 4).expand(*rel.shape[:-1], 4)
  return quat_apply(q, rel)


def in_view(local: torch.Tensor, fov_deg: tuple[float, float], near: float, far: float) -> torch.Tensor:
  """Camera-frame points (..., 3; x forward, y left, z up) inside the frustum and range."""
  x = local[..., 0]
  th, tv = math.tan(math.radians(fov_deg[0]) / 2), math.tan(math.radians(fov_deg[1]) / 2)
  return (x >= near) & (x <= far) & (local[..., 1].abs() <= x * th) & (local[..., 2].abs() <= x * tv)


def masked_fps(
  points: torch.Tensor, valid: torch.Tensor, count: int, generator: torch.Generator | None = None,
  random_start: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Batched farthest-point sampling of the ``valid`` (N, P) of ``points`` (N, P, 3).

  Starts at the valid point farthest from the valid centroid (deterministic) or, with
  ``random_start``, at a random valid one. Returns indices (N, count) and whether each
  is a real pick (N, count): rows with fewer valid points end in repeats marked False."""
  n, p = valid.shape
  pos = points.float()
  if random_start:
    score = torch.rand(n, p, generator=generator, device=pos.device)
  else:
    w = valid.float().unsqueeze(-1)
    centroid = (pos * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)
    score = (pos - centroid).square().sum(-1)
  cur = torch.where(valid, score, -1.0).argmax(1)
  dist = torch.where(valid, torch.inf, -1.0)
  rows = torch.arange(n, device=pos.device)
  sel = torch.empty(n, count, dtype=torch.long, device=pos.device)
  ok = torch.empty(n, count, dtype=torch.bool, device=pos.device)
  for i in range(count):
    sel[:, i] = cur
    ok[:, i] = dist[rows, cur] >= 0
    d = (pos - pos[rows, cur].unsqueeze(1)).square().sum(-1)
    dist = torch.where(dist >= 0, torch.minimum(dist, d), dist)
    dist[rows, cur] = -1.0
    cur = dist.argmax(1)
  return sel, ok


def yaw_twist(q: torch.Tensor) -> torch.Tensor:
  """The rotation angle about world z of rotations ``q`` (..., 4 wxyz), in (-pi, pi]: the
  twist of the swing-twist decomposition (defined for any tilt)."""
  angle = 2.0 * torch.atan2(q[..., 3], q[..., 0])
  return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


def _rotvec_quat(v: torch.Tensor) -> torch.Tensor:
  angle = v.norm(dim=-1)
  return quat_from_angle_axis(angle, v / angle.clamp_min(1e-12).unsqueeze(-1))


# ----------------------------------------------------------------- ray casting


class WarpRays:
  """Visibility by MuJoCo-warp ray casting: ``(origin (N, 3), points (N, P, 3), active (N, P))
  -> (N, P)``, whether the first hit from ``origin`` towards each active point lies within
  ``tolerance`` of it (no hit counts as visible); inactive points are False. The active
  points are packed to the front of each world's rays, as many as the busiest world has."""

  def __init__(
    self, env: ManagerBasedRlEnv, exclude_body: int, groups: tuple[int, ...] = (0, 3), tolerance: float = 0.01
  ):
    import mujoco_warp as mjw
    import warp as wp

    self.wp, self.mjw = wp, mjw
    self.model, self.data = env.sim.wp_model, env.sim.wp_data
    self.exclude_body = exclude_body
    vec6 = wp.types.vector(length=6, dtype=float)
    self.groups = vec6(*[-1.0 if g in groups else 0.0 for g in range(6)])  # -1 includes a group
    self.tolerance = tolerance
    self.rays_cast = 0

  def __call__(self, origin: torch.Tensor, points: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    wp = self.wp
    n, p = active.shape
    count = active.sum(1)
    r = int(count.max()) if n else 0
    out = torch.zeros(n, p, dtype=torch.bool, device=points.device)
    if r == 0:
      return out
    order = torch.argsort((~active).float(), dim=1, stable=True)[:, :r]  # active first
    live = torch.arange(r, device=points.device) < count[:, None]
    target = torch.gather(points, 1, order.unsqueeze(-1).expand(-1, -1, 3))
    d = target - origin.unsqueeze(1)
    length = d.norm(dim=-1).clamp_min(1e-6)
    vec = torch.where(live.unsqueeze(-1), d / length.unsqueeze(-1), d.new_tensor((1.0, 0.0, 0.0))).float().contiguous()
    pnt = origin.unsqueeze(1).expand(n, r, 3).float().contiguous()
    dist = torch.empty(n, r, device=points.device)
    geomid = torch.empty(n, r, dtype=torch.int32, device=points.device)
    normal = torch.empty(n, r, 3, device=points.device)
    exclude = torch.full((r,), self.exclude_body, dtype=torch.int32, device=points.device)
    self.mjw.rays(
      self.model, self.data, wp.from_torch(pnt, dtype=wp.vec3), wp.from_torch(vec, dtype=wp.vec3), self.groups, True,
      wp.from_torch(exclude), wp.from_torch(dist), wp.from_torch(geomid), wp.from_torch(normal, dtype=wp.vec3),
    )  # fmt: skip
    self.rays_cast += n * r
    clear = ((dist < 0) | (dist >= length - self.tolerance)) & live
    return out.scatter_(1, order, clear)


# ---------------------------------------------------------------------- camera


class HeadCamera:
  """The simulated camera of every world (module doc). ``capture`` once per control step
  (before ``observe``); ``reset`` is called by ``capture`` for new episodes."""

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: DepthCfg,
    bank: torch.Tensor,
    noise: bool,
    seed: int,
    ray_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
  ):
    """``bank``: (variants, candidates, 3 | 6) FPS surface points per variant, object frame,
    with their outward normals if 6 (``shape.library_shape_bank(library, cfg.candidates,
    normals=True, outer=True)[:, 0]``); without normals every candidate counts as facing the camera."""
    if max(cfg.history_points, cfg.goal_points) > cfg.cloud_points:
      raise ValueError("history_points and goal_points must fit cloud_points")
    if bank.shape[1] != cfg.candidates:
      raise ValueError(f"the bank has {bank.shape[1]} points per variant, the camera {cfg.candidates}")
    self.env, self.cfg, self.noise = env, cfg, noise
    self.n, self.device, self.dt = env.num_envs, env.device, env.step_dt
    self.cmd = env.command_manager.get_term("motion")
    self.robot = env.scene["robot"]
    names = list(self.robot.body_names)
    self.torso = names.index("torso_link")
    self.hands = [names.index(f"{s}_wrist_yaw_link") for s in ("left", "right")]
    self.normals = bank[..., 3:6].float().to(self.device) if bank.shape[-1] >= 6 else None
    bank = bank[..., :3].float().to(self.device)
    self.bank = bank  # (variants, candidates, 3), object frame
    self.centre = 0.5 * (bank.amin(1) + bank.amax(1))  # (variants, 3)
    if ray_fn is None:
      exclude = int(self.robot.indexing.body_ids[self.torso])
      ray_fn = WarpRays(env, exclude, tolerance=cfg.ray_tolerance)
    self.ray_fn = ray_fn
    self.gen = torch.Generator(device=self.device).manual_seed(seed)
    n, r, p, dev = self.n, cfg.buffer_frames, cfg.cloud_points, self.device
    self.buf = torch.zeros(n, r, p, 3, device=dev)
    self.buf_valid = torch.zeros(n, r, p, dtype=torch.bool, device=dev)
    self.stamp = torch.zeros(n, r, dtype=torch.long, device=dev)
    self.pose = torch.zeros(n, r, 7, device=dev)  # the object's true world pose in each frame
    self.odom = torch.zeros(n, r, 4, device=dev)  # odometry error direction per frame (xyz, yaw)
    self.filled = torch.zeros(n, r, dtype=torch.bool, device=dev)
    self.cursor = torch.zeros(n, dtype=torch.long, device=dev)
    self.delay = torch.full((n,), cfg.eval_latency_steps, dtype=torch.long, device=dev)
    self.phase = torch.zeros(n, device=dev)
    self.depth_scale = torch.ones(n, device=dev)
    self.ext_quat = torch.zeros(n, 4, device=dev)
    self.ext_quat[:, 0] = 1.0
    self.ext_pos = torch.zeros(n, 3, device=dev)
    self.hand_offset = torch.tensor(HAND_OFFSET, device=dev)
    self._stats: dict[str, torch.Tensor] = {}

  # ------------------------------------------------------------------ episodes

  def reset(self, ids: torch.Tensor) -> None:
    cfg, gen, dev, m = self.cfg, self.gen, self.device, len(ids)
    self.filled[ids] = False
    self.cursor[ids] = 0
    if not self.noise:
      self.delay[ids], self.phase[ids], self.depth_scale[ids] = cfg.eval_latency_steps, 0.0, 1.0
      return
    lo, hi = cfg.latency_steps
    self.delay[ids] = torch.randint(lo, hi + 1, (m,), generator=gen, device=dev)
    self.phase[ids] = torch.rand(m, generator=gen, device=dev)
    s0, s1 = cfg.depth_sigma_scale
    self.depth_scale[ids] = s0 + (s1 - s0) * torch.rand(m, generator=gen, device=dev)
    u = lambda scale: (torch.rand(m, 3, generator=gen, device=dev) * 2 - 1) * scale  # noqa: E731
    self.ext_quat[ids] = _rotvec_quat(u(cfg.extrinsic_rot))
    self.ext_pos[ids] = u(cfg.extrinsic_pos)

  def _ticks(self, step: torch.Tensor) -> torch.Tensor:
    """Worlds whose ``rate_hz`` clock ticks in the control step ending now."""
    k = lambda s: torch.floor(s.float() * self.dt * self.cfg.rate_hz + self.phase)  # noqa: E731
    return k(step) > k(step - 1)

  # ------------------------------------------------------------------- capture

  @torch.no_grad()
  def view(self, worlds: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
    """The camera's world pose (N, 3), (N, 4), the candidates in the world (N, P, 3) and in
    the camera frame (x forward, y left, z up), whether each is in the frustum and range,
    and whether it faces the camera with a clear ray (N, P); clean, before any noise.
    ``worlds`` (N bool): cast rays only there (elsewhere nothing is clear)."""
    cfg, d = self.cfg, self.robot.data
    cam_pos, cam_quat = camera_pose(d.body_link_pos_w[:, self.torso], d.body_link_quat_w[:, self.torso])
    obj = self.cmd.object.data
    variant = self.cmd.world_variant
    bank = self.bank[variant]
    q = obj.root_link_quat_w.unsqueeze(1).expand(-1, bank.shape[1], -1)
    world = quat_apply(q, bank) + obj.root_link_pos_w.unsqueeze(1)  # (N, P, 3)
    local = to_frame(cam_pos, cam_quat, world)
    seen = in_view(local, cfg.fov_deg, cfg.near, cfg.far)
    facing = seen
    if self.normals is not None:
      normal = quat_apply(q, self.normals[variant])
      facing = seen & ((normal * (cam_pos.unsqueeze(1) - world)).sum(-1) > 0)
    if worlds is not None:
      facing = facing & worlds.unsqueeze(1)
    return cam_pos, cam_quat, world, local, seen, self.ray_fn(cam_pos, world, facing)

  @torch.no_grad()
  def capture(self, fresh: torch.Tensor, step: torch.Tensor) -> None:
    """Take this step's frame in the worlds whose clock ticks and in new episodes."""
    cfg, dev, gen = self.cfg, self.device, self.gen
    ids = torch.nonzero(fresh).flatten()
    if len(ids):
      self.reset(ids)
    take = self._ticks(step) | fresh
    self._add("captures", 1.0)
    d = self.robot.data
    rows = torch.nonzero(take).flatten()
    if len(rows) == 0:
      return
    cam_pos, cam_quat, world, local, seen, clear = self.view(take)
    visible = seen & clear
    world, local, visible, cam = world[rows], local[rows], visible[rows], cam_pos[rows]
    m = len(rows)
    if self.noise:
      hand_pos = d.body_link_pos_w[rows][:, self.hands]
      hand_quat = d.body_link_quat_w[rows][:, self.hands]
      hands = hand_pos + quat_apply(hand_quat, self.hand_offset.expand_as(hand_pos))  # (m, 2, 3)
      near = torch.cdist(hands, world).amin(-1)  # (m, 2)
      leak = (near.amin(-1) <= cfg.leak_hand_m) & (torch.rand(m, generator=gen, device=dev) < cfg.leak_probability)
      which = near.argmin(-1)
      centre = hands[torch.arange(m, device=dev), which]
      spill = centre.unsqueeze(1) + torch.randn(m, cfg.leak_points, 3, generator=gen, device=dev) * cfg.leak_sigma
      spill_local = to_frame(cam_pos[rows], cam_quat[rows], spill)
      spill_ok = leak.unsqueeze(1) & in_view(spill_local, cfg.fov_deg, cfg.near, cfg.far)
      world = torch.cat([world, spill], 1)
      local = torch.cat([local, spill_local], 1)
      visible = torch.cat([visible, spill_ok], 1)
      z = local[..., 0].clamp_min(1e-3)
      a, b = cfg.depth_sigma
      sigma = (a + b * z.square()) * self.depth_scale[rows].unsqueeze(1)
      eps = torch.randn(z.shape, generator=gen, device=dev) * sigma
      world = cam.unsqueeze(1) + (world - cam.unsqueeze(1)) * (1.0 + eps / z).unsqueeze(-1)
      rate = torch.rand(m, 1, generator=gen, device=dev) * cfg.dropout_max
      visible &= torch.rand(visible.shape, generator=gen, device=dev) >= rate
    sel, ok = masked_fps(world, visible, cfg.cloud_points, gen, random_start=self.noise)
    cloud = torch.gather(world, 1, sel.unsqueeze(-1).expand(-1, -1, 3))
    cloud = torch.where(ok.unsqueeze(-1), cloud, 0.0)
    good = ok.sum(-1) >= cfg.min_points
    if self.noise:
      good &= torch.rand(m, generator=gen, device=dev) >= cfg.frame_loss
    stamp = torch.where(fresh[rows], step[rows] - self.delay[rows], step[rows])
    w = rows[good]
    slot = self.cursor[w]
    self.buf[w, slot] = cloud[good]
    self.buf_valid[w, slot] = ok[good]
    self.stamp[w, slot] = stamp[good]
    obj = self.cmd.object.data
    self.pose[w, slot] = torch.cat([obj.root_link_pos_w[w], obj.root_link_quat_w[w]], -1)
    if self.noise:
      self.odom[w, slot] = torch.randn(len(w), 4, generator=gen, device=dev)
    self.filled[w, slot] = True
    self.cursor[w] = (slot + 1) % cfg.buffer_frames
    self._add("frames", float(m))
    self._add("visible_candidates", visible[:, : cfg.candidates].sum().float())
    self._add("cloud_points", ok.sum().float())
    self._add("frames_kept", good.sum().float())

  # ------------------------------------------------------------------- observe

  @torch.no_grad()
  def observe(self, step: torch.Tensor, torso_pos: torch.Tensor, heading_quat: torch.Tensor) -> dict[str, torch.Tensor]:
    """The newest usable frames in the current torso heading frame (``torso_pos`` world,
    ``heading_quat`` the torso's yaw) and their ages; also ``newest_age`` (N; inf when
    there is none) and ``newest_pose`` (N, 7), the object's true world pose in the newest
    one, for the goal's snapshot (never inputs)."""
    cfg = self.cfg
    h, c, p = cfg.history_frames, cfg.history_points, cfg.cloud_points
    usable = self.filled & (self.stamp + self.delay.unsqueeze(1) <= step.unsqueeze(1))
    key = torch.where(usable, self.stamp.float(), -torch.inf)
    top, idx = key.topk(h, dim=1)
    there = torch.isfinite(top)  # (N, H)
    frames = torch.gather(self.buf, 1, idx[:, :, None, None].expand(-1, -1, p, 3))
    valid = torch.gather(self.buf_valid, 1, idx.unsqueeze(-1).expand(-1, -1, p)) & there.unsqueeze(-1)
    local = to_frame(torso_pos, heading_quat, frames)
    stamps = torch.gather(self.stamp, 1, idx)
    ages = torch.where(there, (step.unsqueeze(1) - stamps).float() * self.dt, 0.0)
    if self.noise:
      odom = torch.gather(self.odom, 1, idx.unsqueeze(-1).expand(-1, -1, 4)) * ages.unsqueeze(-1)  # (N, H, 4)
      turn = quat_from_angle_axis(odom[..., 3] * cfg.odom_yaw, odom.new_tensor((0.0, 0.0, 1.0)).expand(*odom.shape[:2], 3))
      local = quat_apply(turn[:, :, None].expand(*local.shape[:-1], 4), local) + (odom[..., None, :3] * cfg.odom_pos)
      q = self.ext_quat[:, None, None].expand(*local.shape[:-1], 4)
      local = quat_apply(q, local) + self.ext_pos[:, None, None]
    local = torch.where(valid.unsqueeze(-1), local, 0.0)
    newest = torch.where(there[:, 0], ages[:, 0], torch.inf)
    self._add("observed", float(self.n))
    self._add("stale", (newest > cfg.lost_after_s).sum().float())
    self._add("age", torch.where(there[:, 0], ages[:, 0], 0.0).sum())
    return {
      M.CLOUD: local[:, 0].contiguous(),
      M.CLOUD_MASK: valid[:, 0].float(),
      M.CLOUD_AGE: ages[:, :1].contiguous(),
      M.CLOUD_HISTORY: local[:, :, :c].contiguous(),
      M.CLOUD_HISTORY_MASK: valid[:, :, :c].float(),
      M.CLOUD_HISTORY_AGE: ages,
      "newest_age": newest,
      "newest_pose": self.pose[torch.arange(self.n, device=self.device), idx[:, 0]],
    }

  # -------------------------------------------------------------------- stats

  def _add(self, key: str, value) -> None:
    v = value if isinstance(value, torch.Tensor) else torch.tensor(value, device=self.device)
    self._stats[key] = self._stats.get(key, torch.zeros((), device=self.device)) + v

  def pop_stats(self) -> dict[str, float]:
    """Means since the last call: visible candidates and cloud points per frame, kept
    frames, the share of observations whose newest frame is stale, the newest age (s)."""
    s = {k: float(v) for k, v in self._stats.items()}
    self._stats = {}
    frames, seen = max(s.get("frames", 0.0), 1.0), max(s.get("observed", 0.0), 1.0)
    return {
      "perception/visible_candidates": s.get("visible_candidates", 0.0) / frames,
      "perception/cloud_points": s.get("cloud_points", 0.0) / frames,
      "perception/frames_kept": s.get("frames_kept", 0.0) / frames,
      "perception/stale_share": s.get("stale", 0.0) / seen,
      "perception/newest_age_s": s.get("age", 0.0) / seen,
      "perception/rays_per_world": float(getattr(self.ray_fn, "rays_cast", 0)) / max(s.get("captures", 0.0), 1.0) / self.n,
    } | self._reset_rays()

  def _reset_rays(self) -> dict:
    if hasattr(self.ray_fn, "rays_cast"):
      self.ray_fn.rays_cast = 0
    return {}
