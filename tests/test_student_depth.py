"""The depth student: the simulated head camera (supermimic.student.perception) and the
goal clouds (supermimic.student.goal) and the model's depth tokens (supermimic.student.model)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_inv, quat_mul
from tensordict import TensorDict

from supermimic.student import model as M
from supermimic.student.goal import GoalClouds
from supermimic.student.perception import (
  D435_PITCH,
  D435_POS,
  DepthCfg,
  HeadCamera,
  camera_pose,
  in_view,
  masked_fps,
  to_frame,
  yaw_twist,
)

DT = 0.02


def euler(roll: float, pitch: float, yaw: float, n: int = 1) -> torch.Tensor:
  f = lambda v: torch.full((n,), float(v))  # noqa: E731
  return quat_from_euler_xyz(f(roll), f(pitch), f(yaw))


# ------------------------------------------------------------------ geometry


def test_camera_looks_down_from_the_head():
  pos, quat = camera_pose(torch.zeros(1, 3), euler(0, 0, 0))
  torch.testing.assert_close(pos, torch.tensor([D435_POS]))
  axis = quat_apply(quat, torch.tensor([[1.0, 0.0, 0.0]]))
  torch.testing.assert_close(axis, torch.tensor([[math.cos(D435_PITCH), 0.0, -math.sin(D435_PITCH)]]))
  # A point 1 m along the optical axis is in view; one behind the camera or too near is not.
  points = pos[:, None] + torch.stack([axis, -axis, 0.1 * axis], 1)
  local = to_frame(pos, quat, points)
  assert in_view(local, (69.4, 42.5), 0.28, 3.0).tolist() == [[True, False, False]]
  # The frustum edges: just inside and just outside half the horizontal field of view.
  half = math.radians(69.4) / 2
  edge = torch.tensor([[[1.0, math.tan(half) * 0.99, 0.0], [1.0, math.tan(half) * 1.01, 0.0]]])
  assert in_view(edge, (69.4, 42.5), 0.28, 3.0).tolist() == [[True, False]]


def test_masked_fps_picks_valid_points_far_apart():
  g = torch.Generator().manual_seed(0)
  points = torch.rand(3, 50, 3, generator=g)
  valid = torch.rand(3, 50, generator=g) > 0.3
  valid[2] = False
  valid[2, :5] = True  # only five points
  sel, ok = masked_fps(points, valid, 8)
  for b in range(2):
    assert bool(ok[b].all()) and bool(valid[b, sel[b]].all()) and len(set(sel[b].tolist())) == 8
  assert ok[2].tolist() == [True] * 5 + [False] * 3 and set(sel[2, :5].tolist()) == set(range(5))
  # Farthest-point property: each pick is the valid point farthest from the earlier ones.
  b, pts = 0, points[0]
  for i in range(1, 8):
    d = torch.cdist(pts, pts[sel[b, :i]]).amin(-1).masked_fill(~valid[b], -1)
    assert int(d.argmax()) == int(sel[b, i])


def test_yaw_twist_reads_the_turn_about_world_z():
  for yaw in (0.3, -2.0, 3.0):
    torch.testing.assert_close(yaw_twist(euler(0, 0, yaw)), torch.tensor([yaw]))
  # A tilt after the yaw does not change it much; the twist of a pure tilt is zero.
  torch.testing.assert_close(yaw_twist(euler(0.0, 0.4, 0.0)), torch.tensor([0.0]))
  tilted = quat_mul(euler(0, 0, 1.0), euler(0.2, 0.0, 0.0))
  assert abs(float(yaw_twist(tilted)) - 1.0) < 1e-5
  # The remaining turn between two orientations, R_goal R_now^-1.
  now, goal = euler(0, 0, 0.5), euler(0, 0, -1.0)
  torch.testing.assert_close(yaw_twist(quat_mul(goal, quat_inv(now))), torch.tensor([-1.5]))


# ------------------------------------------------------------------- camera


class FakeEnv:
  """What ``HeadCamera`` reads from an env: a robot at the origin facing +x, an object of
  one variant, and the step clock."""

  def __init__(self, n: int, object_pos, object_quat=None):
    self.num_envs, self.device, self.step_dt = n, "cpu", DT
    names = ["pelvis", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]
    data = SimpleNamespace(
      body_link_pos_w=torch.zeros(n, len(names), 3),
      body_link_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, len(names), 1),
    )
    data.body_link_pos_w[:, 2:, 1] = torch.tensor([3.0, -3.0])  # hands far away
    self.robot = SimpleNamespace(body_names=names, data=data)
    obj = SimpleNamespace(
      root_link_pos_w=torch.as_tensor(object_pos, dtype=torch.float32).expand(n, 3).clone(),
      root_link_quat_w=(euler(0, 0, 0, n) if object_quat is None else object_quat).clone(),
    )
    self.cmd = SimpleNamespace(object=SimpleNamespace(data=obj), world_variant=torch.zeros(n, dtype=torch.long))
    self.command_manager = SimpleNamespace(get_term=lambda name: self.cmd)
    self.scene = {"robot": self.robot}


def grid_bank(count: int = 64) -> torch.Tensor:
  """A flat 0.4 m square of points facing up, (1, count, 3), object frame."""
  side = int(math.sqrt(count))
  u = torch.linspace(-0.2, 0.2, side)
  x, y = torch.meshgrid(u, u, indexing="ij")
  return torch.stack([x.flatten(), y.flatten(), torch.zeros(side * side)], -1)[None]


def small_depth_cfg(**kw) -> DepthCfg:
  base = dict(candidates=64, cloud_points=32, history_frames=3, history_points=8, goal_points=8, min_points=4)
  return DepthCfg(**{**base, **kw})


def all_visible(origin, points, active):
  return active.clone()


def test_clean_camera_sees_the_object_in_the_torso_frame():
  env = FakeEnv(2, (0.6, 0.0, 0.0))
  cfg = small_depth_cfg()
  cam = HeadCamera(env, cfg, grid_bank(), noise=False, seed=0, ray_fn=all_visible)
  step = torch.zeros(2, dtype=torch.long)
  cam.capture(torch.ones(2, dtype=torch.bool), step)
  out = cam.observe(step, torch.zeros(2, 3), euler(0, 0, 0, 2))
  # A fresh episode has a frame at once, as old as the nominal latency.
  torch.testing.assert_close(out[M.CLOUD_AGE], torch.full((2, 1), cfg.eval_latency_steps * DT))
  mask = out[M.CLOUD_MASK] > 0.5
  assert bool(mask.any())
  # Every observed point is a bank point placed at the object (torso at the origin, no turn).
  world = grid_bank()[0] + torch.tensor([0.6, 0.0, 0.0])
  pts = out[M.CLOUD][0][mask[0]]
  assert float(torch.cdist(pts, world).amin(-1).max()) < 1e-3  # cdist round-off
  # Only points in the camera's view are kept.
  cam_pos, cam_quat = camera_pose(torch.zeros(1, 3), euler(0, 0, 0))
  local = to_frame(cam_pos, cam_quat, pts[None])
  assert bool(in_view(local, cfg.fov_deg, cfg.near, cfg.far).all())
  # The history's newest frame is the same frame, subsampled (its first points).
  torch.testing.assert_close(out[M.CLOUD_HISTORY][:, 0], out[M.CLOUD][:, : cfg.history_points])
  assert out[M.CLOUD_HISTORY_MASK][:, 1:].sum() == 0  # no older frames yet


def test_frames_arrive_at_the_rate_after_the_latency_and_move_with_the_robot():
  env = FakeEnv(1, (0.6, 0.0, 0.0))
  cfg = small_depth_cfg(eval_latency_steps=4)
  cam = HeadCamera(env, cfg, grid_bank(), noise=False, seed=0, ray_fn=all_visible)
  ages, counts = [], []
  for s in range(30):
    step = torch.tensor([s])
    cam.capture(torch.tensor([s == 0]), step)
    out = cam.observe(step, torch.zeros(1, 3), euler(0, 0, 0))
    ages.append(float(out[M.CLOUD_AGE]))
    counts.append(int((out[M.CLOUD_HISTORY_MASK].amax(-1) > 0.5).sum()))
  # 30 Hz at 50 Hz control: a new frame every 1-2 steps, usable 4 steps later (until the
  # first one after the reset arrives, the reset's own frame ages).
  assert max(ages[6:]) <= (4 + 2) * DT + 1e-6 and min(ages) >= 4 * DT - 1e-6 and ages[5] > ages[0]
  assert counts[-1] == cfg.history_frames
  # Ages of the history: newest first, increasing.
  hist = out[M.CLOUD_HISTORY_AGE][0]
  assert bool((hist[1:] > hist[:-1]).all())
  # The robot turns 90 deg left: the object, straight ahead before, is now on its right.
  step = torch.tensor([30])
  turned = euler(0, 0, math.pi / 2)
  out = cam.observe(step, torch.zeros(1, 3), turned)
  pts = out[M.CLOUD][0][out[M.CLOUD_MASK][0] > 0.5]
  assert float(pts[:, 1].mean()) < -0.5 and abs(float(pts[:, 0].mean())) < 0.25


def test_hidden_object_gives_no_frame_and_the_old_one_ages():
  env = FakeEnv(1, (0.6, 0.0, 0.0))
  cfg = small_depth_cfg(eval_latency_steps=2)
  seen = [True]
  ray = lambda origin, points, active: active & seen[0]  # noqa: E731
  cam = HeadCamera(env, cfg, grid_bank(), noise=False, seed=0, ray_fn=ray)
  cam.capture(torch.tensor([True]), torch.tensor([0]))
  seen[0] = False
  for s in range(1, 20):
    cam.capture(torch.tensor([False]), torch.tensor([s]))
  out = cam.observe(torch.tensor([19]), torch.zeros(1, 3), euler(0, 0, 0))
  torch.testing.assert_close(out[M.CLOUD_AGE], torch.tensor([[(19 + 2) * DT]]))
  assert float(out["newest_age"]) > 0.2
  # A new episode drops the old frames.
  cam.capture(torch.tensor([True]), torch.tensor([0]))
  out = cam.observe(torch.tensor([0]), torch.zeros(1, 3), euler(0, 0, 0))
  assert out[M.CLOUD_MASK].sum() == 0 and math.isinf(float(out["newest_age"]))


def test_back_faces_are_hidden_without_a_ray():
  bank = grid_bank()
  up = torch.cat([bank, torch.tensor([0.0, 0.0, 1.0]).expand_as(bank)], -1)
  down = torch.cat([bank, torch.tensor([0.0, 0.0, -1.0]).expand_as(bank)], -1)
  asked = []

  def ray(origin, points, active):
    asked.append(int(active.sum()))
    return active.clone()

  for normals, faces in ((up, True), (down, False)):
    env = FakeEnv(1, (0.6, 0.0, 0.0))
    cam = HeadCamera(env, small_depth_cfg(), normals, noise=False, seed=0, ray_fn=ray)
    *_, seen, clear = cam.view()
    assert bool(seen.any()) and bool((clear == (seen & faces)).all())
  assert asked[0] > 0 and asked[1] == 0


def test_noisy_camera_stays_near_the_surface():
  env = FakeEnv(64, (0.6, 0.0, 0.0))
  cfg = small_depth_cfg(frame_loss=0.0)
  cam = HeadCamera(env, cfg, grid_bank(), noise=True, seed=3, ray_fn=all_visible)
  step = torch.zeros(64, dtype=torch.long)
  cam.capture(torch.ones(64, dtype=torch.bool), step)
  out = cam.observe(step, torch.zeros(64, 3), euler(0, 0, 0, 64))
  world = grid_bank()[0] + torch.tensor([0.6, 0.0, 0.0])
  mask = out[M.CLOUD_MASK] > 0.5
  d = torch.cdist(out[M.CLOUD][mask][None], world[None])[0].amin(-1)
  assert float(d.median()) < 0.02 and float(d.max()) < 0.15  # extrinsic + depth noise, no leak (hands far)
  ages = out[M.CLOUD_AGE][:, 0] / DT
  assert set(torch.round(ages).long().tolist()) <= set(range(cfg.latency_steps[0], cfg.latency_steps[1] + 1))


def test_each_frame_keeps_the_pose_the_object_had_when_it_was_taken():
  env = FakeEnv(1, (0.6, 0.0, 0.0))
  cam = HeadCamera(env, small_depth_cfg(eval_latency_steps=4), grid_bank(), noise=False, seed=0, ray_fn=all_visible)
  obj = env.cmd.object.data
  for s in range(12):
    obj.root_link_pos_w[0, 0] = 0.6 + 0.01 * s
    cam.capture(torch.tensor([s == 0]), torch.tensor([s]))
    out = cam.observe(torch.tensor([s]), torch.zeros(1, 3), euler(0, 0, 0))
  taken = 11 - round(float(out["newest_age"]) / DT)
  torch.testing.assert_close(out["newest_pose"][0, 0], torch.tensor(0.6 + 0.01 * taken))
  world = grid_bank()[0] + out["newest_pose"][0, :3]
  assert float(torch.cdist(out[M.CLOUD][0][out[M.CLOUD_MASK][0] > 0.5], world).amin(-1).max()) < 1e-3


# -------------------------------------------------------------- goal clouds


def issued(oriented: bool, valid: torch.Tensor | None = None):
  """One world whose goal was issued with four body points of an object at (1, 0, 0.5)
  turned by 0.4 rad, seen while it now stands 5 cm further on."""
  g = GoalClouds(1, 4, "cpu")
  g.oriented[:] = oriented
  body = torch.tensor([[0.2, 0.0, 0.1], [-0.2, 0.0, 0.1], [0.0, 0.3, 0.1], [0.2, 0.3, 0.1]])
  pos, quat, centre = torch.tensor([[1.0, 0.0, 0.5]]), euler(0, 0, 0.4), torch.tensor([[0.0, 0.05, 0.1]])
  points = quat_apply(quat.expand(4, 4), body)[None] + pos[:, None]
  valid = torch.ones(1, 4, dtype=torch.bool) if valid is None else valid
  g.issue(torch.tensor([0]), points, valid, pos, quat, pos + torch.tensor([[0.05, 0.0, 0.0]]), quat, centre)
  return g, body, points, pos, quat, centre


def test_goal_points_are_the_snapshot_placed_at_the_goal_pose():
  g, body, points, _, _, centre = issued(oriented=True)
  goal_pos = torch.tensor([[[2.0, 1.0, 0.5], [0.0, -1.0, 0.7]]])
  goal_quat = torch.stack([euler(0, 0, 1.5)[0], euler(0.3, -0.2, -2.0)[0]])[None]
  out = g.place(goal_pos, goal_quat, centre)
  for k in range(2):
    want = quat_apply(goal_quat[0, k].expand(4, 4), body) + goal_pos[0, k]
    torch.testing.assert_close(out[0, k], want, atol=1e-5, rtol=0)
  torch.testing.assert_close(g.points, points)
  # The upper system's error: a shift, and a turn about the vertical through the goal's centre.
  g.shift[:], g.turn[:] = torch.tensor([0.1, 0.0, 0.0]), 0.5
  off = g.place(goal_pos, goal_quat, centre)[0, 0]
  c = quat_apply(goal_quat[0, 0], centre[0]) + goal_pos[0, 0]
  want = quat_apply(euler(0, 0, 0.5).expand(4, 4), out[0, 0] - c) + c + torch.tensor([0.1, 0.0, 0.0])
  torch.testing.assert_close(off, want, atol=1e-5, rtol=0)


def test_goal_without_an_orientation_is_one_place_that_tells_no_turn():
  g, _, points, pos, quat, centre = issued(oriented=False)
  assert bool(g.seen.all()) and bool((g.points == g.points[:, :1]).all())
  torch.testing.assert_close(g.points[0, 0], points[0].mean(0))
  goal_pos = torch.tensor([[[2.0, 1.0, 0.5]]])
  # The goal moves by what the object's centre moves, whatever the turn about it.
  centre_goal = goal_pos[0, 0] + quat_apply(quat, centre)[0]
  for yaw in (0.4, 2.0):
    turned = euler(0, 0, yaw)
    p = centre_goal - quat_apply(turned, centre)[0]  # the pose that keeps the centre there
    out = g.place(p[None, None], turned[None], centre)
    moved = centre_goal - (pos + quat_apply(quat, centre))[0]
    torch.testing.assert_close(out[0, 0], (points[0].mean(0) + moved).expand(4, 3), atol=1e-5, rtol=0)


def test_goal_before_anything_is_seen_is_the_centre():
  g, _, _, pos, quat, centre = issued(oriented=True, valid=torch.zeros(1, 4, dtype=torch.bool))
  assert not bool(g.seen.any()) and bool(g.valid.all())
  now = pos + torch.tensor([[0.05, 0.0, 0.0]]) + quat_apply(quat, centre)
  torch.testing.assert_close(g.points[0], now.expand(4, 3))
  goal_pos, goal_quat = torch.tensor([[[2.0, 1.0, 0.5]]]), euler(0, 0, 1.5)[None]
  want = goal_pos[0, 0] + quat_apply(goal_quat[0], centre)[0]
  torch.testing.assert_close(g.place(goal_pos, goal_quat, centre)[0, 0], want.expand(4, 3), atol=1e-6, rtol=0)


# -------------------------------------------------------------------- model


def depth_cfg(**kw) -> M.StudentModelCfg:
  base = dict(
    d_model=32, encoder_num_layers=2, encoder_num_heads=4, encoder_ffn_dim=64, head_hidden_dims=(32, 32),
    object_repr="depth", use_shape=False, keyframe_history=0, object_goal_steps=10, cloud_points=32,
    object_patches=8, patch_neighbors=4, cloud_history_frames=3, cloud_history_points=8, goal_points=8,
  )  # fmt: skip
  return M.StudentModelCfg(**{**base, **kw})


def depth_batch(cfg: M.StudentModelCfg, b: int = 6, seed: int = 0) -> TensorDict:
  g = torch.Generator().manual_seed(seed)
  r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
  k, nb, p, f, q, ng = cfg.num_times, cfg.num_bodies, cfg.cloud_points, cfg.cloud_history_frames, cfg.cloud_history_points, cfg.object_goal_steps
  cloud_mask = torch.ones(b, p)
  cloud_mask[1, 20:] = 0.0  # world 1: a partial frame
  cloud_mask[2] = 0.0  # world 2: no frame
  hist_mask = torch.ones(b, f, q)
  hist_mask[2] = 0.0
  hist_mask[0, 2] = 0.0  # world 0: two frames so far
  goal_mask = torch.zeros(b, ng)
  goal_mask[3:] = 1.0  # worlds 3-5 object mode (dense)
  goal_mask[5, 1:] = 0.0  # world 5 sparse
  point_mask = torch.ones(b, cfg.goal_points)
  point_mask[4, 5:] = 0.0  # world 4: a snapshot of five points
  td = {
    M.PROPRIO: r(b, cfg.proprio_steps, cfg.proprio_dim),
    M.DENSE: r(b, k, cfg.dense_dim),
    M.DENSE_MASK: torch.zeros(b, k),
    M.CART: r(b, k, nb, 12),
    M.CART_MASK: torch.zeros(b, k, nb, 3),
    M.COND_TIMES: torch.rand(b, k, generator=g),
    M.CLOUD: r(b, p, 3) * 0.3 + torch.tensor([0.6, 0.0, -0.5]),
    M.CLOUD_MASK: cloud_mask,
    M.CLOUD_AGE: torch.full((b, 1), 0.08),
    M.CLOUD_HISTORY: r(b, f, q, 3) * 0.3,
    M.CLOUD_HISTORY_MASK: hist_mask,
    M.CLOUD_HISTORY_AGE: torch.linspace(0.08, 0.2, f).expand(b, f).clone(),
    M.GOAL_CLOUD: r(b, ng, cfg.goal_points, 3) * 0.3,
    M.GOAL_SOURCE: r(b, cfg.goal_points, 3) * 0.3,
    M.GOAL_CLOUD_MASK: point_mask,
    M.OBJECT_GOAL_TIMES: torch.linspace(0.02, 3.0, ng).expand(b, ng).clone(),
    M.OBJECT_GOAL_MASK: goal_mask,
  }
  td[M.CART_MASK][0, :, 30, :2] = 1.0  # world 0 vr3pt (head)
  return TensorDict(td, batch_size=[b])


def init_depth_model(cfg: M.StudentModelCfg) -> M.FlowStudent:
  torch.manual_seed(0)
  model = M.FlowStudent(cfg)
  for p in model.parameters():  # move the zero-initialized embeddings off zero
    if p.dim() <= 2 and p.abs().sum() == 0:
      torch.nn.init.normal_(p, std=0.1)
  return model


def test_depth_model_ignores_padding_and_reads_what_is_there():
  cfg = depth_cfg()
  model = init_depth_model(cfg).eval()
  assert set(model.in_keys) >= {M.CLOUD, M.CLOUD_HISTORY, M.GOAL_CLOUD, M.GOAL_SOURCE} and M.OBJECT_HISTORY not in model.in_keys
  td = depth_batch(cfg)
  assert model.act(td).shape == (6, cfg.action_dim)
  ref = model.encode_cond(td)
  # What is masked carries nothing: points, history frames, goal slots.
  other = td.clone()
  noise = lambda key: torch.randn_like(other[key])  # noqa: E731
  hidden = other[M.CLOUD_MASK] < 0.5
  other[M.CLOUD] = torch.where(hidden[..., None], noise(M.CLOUD), other[M.CLOUD])
  hidden = other[M.CLOUD_HISTORY_MASK] < 0.5
  other[M.CLOUD_HISTORY] = torch.where(hidden[..., None], noise(M.CLOUD_HISTORY), other[M.CLOUD_HISTORY])
  gone = other[M.CLOUD_HISTORY_MASK].amax(-1) < 0.5
  other[M.CLOUD_HISTORY_AGE] = torch.where(gone, torch.rand(6, cfg.cloud_history_frames), other[M.CLOUD_HISTORY_AGE])
  hidden = other[M.OBJECT_GOAL_MASK] < 0.5
  no_point = other[M.GOAL_CLOUD_MASK] < 0.5
  gone = hidden[:, :, None] | no_point[:, None]
  other[M.GOAL_CLOUD] = torch.where(gone[..., None], noise(M.GOAL_CLOUD), other[M.GOAL_CLOUD])
  gone = hidden.all(-1)[:, None] | no_point
  other[M.GOAL_SOURCE] = torch.where(gone[..., None], noise(M.GOAL_SOURCE), other[M.GOAL_SOURCE])
  other[M.OBJECT_GOAL_TIMES] = torch.where(hidden, torch.rand(6, 10), other[M.OBJECT_GOAL_TIMES])
  torch.testing.assert_close(model.encode_cond(other), ref, rtol=1e-5, atol=1e-5)
  # What is there changes its own world only.
  for key, worlds in ((M.CLOUD, [0, 1, 3, 4, 5]), (M.GOAL_CLOUD, [3, 4, 5]), (M.CLOUD_HISTORY_AGE, [0, 1, 3, 4, 5])):
    other = td.clone()
    other[key] = other[key] + 0.3
    changed = (model.encode_cond(other) - ref).abs().amax(-1) > 1e-6
    assert torch.nonzero(changed).flatten().tolist() == worlds, key


def test_depth_patches_do_not_depend_on_the_point_order_past_the_centres():
  cfg = depth_cfg()
  model = init_depth_model(cfg).eval()
  td = depth_batch(cfg)
  ref = model.encode_cond(td)
  c = cfg.object_patches
  perm = torch.cat([torch.arange(c), c + torch.randperm(cfg.cloud_points - c)])
  other = td.clone()
  other[M.CLOUD] = other[M.CLOUD][:, perm]
  other[M.CLOUD_MASK] = other[M.CLOUD_MASK][:, perm]
  torch.testing.assert_close(model.encode_cond(other), ref, rtol=1e-5, atol=1e-5)


def test_goal_token_tells_a_turned_goal_and_not_its_point_order():
  cfg = depth_cfg()
  model = init_depth_model(cfg).eval()
  td = depth_batch(cfg)
  ref = model.encode_cond(td)
  # The points' order is nothing (goal and source stay paired, with their mask) ...
  perm = torch.randperm(cfg.goal_points)
  other = td.clone()
  other[M.GOAL_CLOUD] = other[M.GOAL_CLOUD][:, :, perm]
  other[M.GOAL_SOURCE], other[M.GOAL_CLOUD_MASK] = other[M.GOAL_SOURCE][:, perm], other[M.GOAL_CLOUD_MASK][:, perm]
  torch.testing.assert_close(model.encode_cond(other), ref, rtol=1e-5, atol=1e-5)
  # ... the goal turned about its own mean is another goal, for the object-mode worlds.
  w = td[M.GOAL_CLOUD_MASK][:, None, :, None]
  mean = (td[M.GOAL_CLOUD] * w).sum(2, keepdim=True) / w.sum(2, keepdim=True)
  off = td[M.GOAL_CLOUD] - mean
  other = td.clone()
  other[M.GOAL_CLOUD] = quat_apply(euler(0, 0, 1.0).expand(*off.shape[:3], 4).contiguous(), off) + mean
  changed = (model.encode_cond(other) - ref).abs().amax(-1) > 1e-6
  assert torch.nonzero(changed).flatten().tolist() == [3, 4, 5]


def test_depth_loss_trains_every_group():
  cfg = depth_cfg()
  model = init_depth_model(cfg).train()
  loss, info = model.loss(depth_batch(cfg), torch.randn(6, cfg.action_dim))
  loss.backward()
  assert torch.isfinite(loss) and "aux_chamfer_cm" not in info
  groups = {model.parameter_group(n) for n, p in model.named_parameters() if p.grad is not None}
  assert groups == set(M.GROUP_PREFIXES) - {"contact", "goals"}
  assert model.goal_point_mlp[0].weight.grad.abs().sum() > 0


# --------------------------------------------------------------- the goal's scores


def test_goal_scores_read_the_last_frame():
  from supermimic.student.evaluate import _goal_fields, _wrap, summarize_goal

  rad = lambda *d: np.radians(np.array(d, dtype=float))  # noqa: E731
  end = {
    "pos_err": np.array([0.1, 0.1, 0.5, np.nan]), "yaw_err": rad(10, -60, 0, np.nan),
    "asked": rad(90, -90, 5, np.nan), "turned": rad(80, -30, 40, np.nan),
  }  # fmt: skip
  fell = [False, False, False, True]
  clips = [
    {"type": "box", "kind": "hand", "scored": True, "fell": f, **x} for f, x in zip(fell, _goal_fields(end), strict=True)
  ]
  out = summarize_goal(clips)
  assert out["all/goal_position_rate"] == 0.5 and out["all/goal_pose_rate"] == 0.25
  assert abs(out["all/goal_yaw_err_deg"] - 70 / 3) < 1e-6  # the diverged clip stays out of the means
  assert abs(out["all/goal_turn_ratio"] - 110 / 180) < 1e-6  # only the clips that ask for a turn
  torch.testing.assert_close(_wrap(torch.tensor([3.5 * math.pi, -1.0])), torch.tensor([-0.5 * math.pi, -1.0]))
