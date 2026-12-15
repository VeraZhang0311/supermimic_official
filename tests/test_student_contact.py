"""The contact student: the object as surface points in the torso frame, contact hints,
the proposer, and the contact labels' pure helpers."""

from __future__ import annotations

import math

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_euler_xyz
from tensordict import TensorDict

from supermimic.student import model as M
from supermimic.student.condition import (
  compact,
  expand,
  jitter_hints,
  nearest_point,
  position_noise,
  rot6,
)
from supermimic.student.contact import MIRROR, labels_at, next_contact, onset_bin
from supermimic.student.shape import farthest_point_sample, union_surface_points

from .test_student_model import batch as pose_batch
from .test_student_model import init_model, small_cfg


def points_cfg(**kw) -> M.StudentModelCfg:
  base = dict(
    object_goal_steps=10, object_repr="points", contact_limbs=4, object_patches=8, patch_neighbors=4,
    object_keypoints=4, pointer_dim=16,
  )  # fmt: skip
  base.update(kw)
  return small_cfg(**base)


def random_quat(n: int, g: torch.Generator) -> torch.Tensor:
  q = torch.randn(n, 4, generator=g)
  return q / q.norm(dim=-1, keepdim=True)


def pose9(n: int, g: torch.Generator) -> torch.Tensor:
  return torch.cat([torch.randn(n, 3, generator=g), rot6(random_quat(n, g))], dim=-1)


def points_batch(cfg: M.StudentModelCfg, b: int = 6, seed: int = 0) -> TensorDict:
  """``test_student_model.batch`` with real poses, a point set with unit normals, and
  hints and labels; worlds 3 and 4 are in object mode, world 3 with two hints."""
  td = pose_batch(cfg, b, seed)
  g = torch.Generator().manual_seed(seed + 100)
  td[M.OBJECT_HISTORY] = pose9(b * cfg.object_history_steps, g).view(b, cfg.object_history_steps, 9)
  td[M.KEYFRAME_OBJECT] = pose9(b, g)
  td[M.PAST_OBJECT] = pose9(b * cfg.keyframe_history, g).view(b, cfg.keyframe_history, 9)
  td[M.OBJECT_GOAL] = pose9(b * cfg.object_goal_steps, g).view(b, cfg.object_goal_steps, 9)
  td[M.OBJECT_GOAL_MASK][4] = 1.0
  pts = torch.randn(b, cfg.object_points, 3, generator=g) * 0.3
  normals = torch.nn.functional.normalize(torch.randn(b, cfg.object_points, 3, generator=g), dim=-1)
  td[M.SHAPE] = torch.cat([pts, normals], dim=-1)
  nl = cfg.contact_limbs
  td[M.HINT_POINT] = torch.randint(cfg.object_points, (b, nl), generator=g)
  td[M.HINT_BIN] = torch.randint(cfg.contact_bins, (b, nl), generator=g)
  td[M.HINT_AGE] = torch.rand(b, nl, generator=g) * 0.5
  td[M.HINT_MASK] = torch.zeros(b, nl)
  td[M.HINT_MASK][3, :2] = 1.0
  td[M.LABEL_BIN] = torch.randint(cfg.contact_bins + 1, (b, nl), generator=g)
  td[M.LABEL_POINT] = pts[:, :nl] + 0.01
  return td


def relabel(td: TensorDict, q: torch.Tensor) -> TensorDict:
  """The same scene with the object's body frame turned by ``q`` (3, 3): body-frame
  points p -> q^T p, every object orientation R -> R q."""

  def turn(x):
    r = M.rot6_matrix(x[..., 3:9]) @ q
    return torch.cat([x[..., :3], r[..., :, 0], r[..., :, 2]], dim=-1)

  out = td.clone()
  for key in (M.OBJECT_HISTORY, M.KEYFRAME_OBJECT, M.PAST_OBJECT, M.OBJECT_GOAL):
    out[key] = turn(td[key])
  shape = td[M.SHAPE]
  out[M.SHAPE] = torch.cat([shape[..., :3] @ q] + ([shape[..., 3:] @ q] if shape.shape[-1] == 6 else []), dim=-1)
  out[M.LABEL_POINT] = td[M.LABEL_POINT] @ q
  return out


def test_points_student_is_blind_to_the_object_body_frame():
  """Relabelling the object's frame moves nothing in the world: the feature, the action
  and the proposer's logits stay the same."""
  cfg = points_cfg()
  model = init_model(cfg).eval()
  td = points_batch(cfg)
  g = torch.Generator().manual_seed(7)
  for _ in range(3):
    q = matrix_from_quat(random_quat(1, g))[0]
    other = relabel(td, q)
    h, aux = model._encode(td)
    h2, aux2 = model._encode(other)
    torch.testing.assert_close(h2, h, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(model.act(other), model.act(td), rtol=1e-4, atol=1e-4)
    for a, b in zip(model.proposer_logits(h, aux), model.proposer_logits(h2, aux2), strict=True):
      torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-4)
    loss = model.loss(td, torch.zeros(6, cfg.action_dim), torch.Generator().manual_seed(0))[0]
    loss2 = model.loss(other, torch.zeros(6, cfg.action_dim), torch.Generator().manual_seed(0))[0]
    torch.testing.assert_close(loss2, loss, rtol=1e-4, atol=1e-4)


def test_pose_student_depends_on_the_body_frame():
  """The check above has teeth: the pose representation does change."""
  cfg = small_cfg(object_goal_steps=10)
  model = init_model(cfg).eval()
  td = points_batch(points_cfg())
  td[M.SHAPE] = td[M.SHAPE][..., :3].contiguous()
  q = matrix_from_quat(quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.full((1,), math.pi / 2)))[0]
  other = relabel(td, q)
  assert (model.encode_cond(other) - model.encode_cond(td)).abs().amax() > 1e-3


def test_points_student_moves_with_the_object():
  """Turning the object in the torso frame (every pose) changes the feature."""
  cfg = points_cfg()
  model = init_model(cfg).eval()
  td = points_batch(cfg)
  other = td.clone()
  other[M.OBJECT_HISTORY] = td[M.OBJECT_HISTORY] + torch.tensor([0.2, 0, 0, 0, 0, 0, 0, 0, 0])
  assert ((model.encode_cond(other) - model.encode_cond(td)).abs().amax(-1) > 1e-5).all()


def test_hidden_hints_and_hidden_poses_carry_nothing():
  cfg = points_cfg()
  model = init_model(cfg).eval()
  td = points_batch(cfg)
  ref = model.encode_cond(td)
  other = td.clone()
  hidden = ~other[M.HINT_MASK].bool()
  g = torch.Generator().manual_seed(3)
  other[M.HINT_POINT] = torch.where(hidden, torch.randint(cfg.object_points, hidden.shape, generator=g), td[M.HINT_POINT])
  other[M.HINT_BIN] = torch.where(hidden, torch.randint(cfg.contact_bins, hidden.shape, generator=g), td[M.HINT_BIN])
  other[M.HINT_AGE] = torch.where(hidden, torch.rand(hidden.shape, generator=g), td[M.HINT_AGE])
  goal_hidden = ~other[M.OBJECT_GOAL_MASK].bool()
  other[M.OBJECT_GOAL] = torch.where(goal_hidden[..., None], torch.zeros_like(td[M.OBJECT_GOAL]), td[M.OBJECT_GOAL])
  other[M.KEYFRAME_OBJECT] = torch.where(other[M.KEYFRAME_OBJECT_MASK].bool(), td[M.KEYFRAME_OBJECT], 0.0)
  torch.testing.assert_close(model.encode_cond(other), ref, rtol=1e-5, atol=1e-5)
  # Zero (undefined) poses behind the masks keep the gradients finite.
  model.train()
  loss, _ = model.loss(other, torch.randn(6, cfg.action_dim))
  loss.backward()
  assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_visible_hints_change_their_world_only():
  cfg = points_cfg()
  model = init_model(cfg).eval()
  td = points_batch(cfg)
  ref = model.encode_cond(td)
  for key, value in (
    (M.HINT_POINT, (td[M.HINT_POINT] + 1) % cfg.object_points),
    (M.HINT_BIN, (td[M.HINT_BIN] + 1) % cfg.contact_bins),
    (M.HINT_AGE, td[M.HINT_AGE] + 0.2),
  ):
    other = td.clone()
    other[key] = value
    changed = (model.encode_cond(other) - ref).abs().amax(-1) > 1e-6
    assert changed.tolist() == [False, False, False, True, False, False], key


def test_proposer_loss_only_on_hint_free_object_samples():
  cfg = points_cfg(train_condition_dropout=0.0)
  model = init_model(cfg).train()
  td = points_batch(cfg)
  target = torch.randn(6, cfg.action_dim)
  loss, info = model.loss(td, target)
  assert float(info["proposer_samples"]) == 1.0  # world 4: object mode, no hint (world 3 has two)
  loss.backward()
  groups = {model.parameter_group(n) for n, p in model.named_parameters() if p.grad is not None}
  assert groups == set(M.GROUP_PREFIXES)
  assert model.proposer_key[0].weight.grad.abs().sum() > 0
  # Without the hint-free world the proposer adds nothing.
  td[M.OBJECT_GOAL_MASK][4] = 0.0
  model.zero_grad()
  loss, info = model.loss(td, target)
  assert float(info["proposer_samples"]) == 0.0
  loss.backward()
  assert model.proposer_key[0].weight.grad is None or model.proposer_key[0].weight.grad.abs().sum() == 0


def test_propose_gives_consistent_hints():
  cfg = points_cfg()
  model = init_model(cfg).eval()
  td = points_batch(cfg)
  out = model.propose(td)
  assert out[M.HINT_BIN].shape == (6, 4) and out[M.HINT_POINT].shape == (6, 4)
  assert torch.equal(out[M.HINT_MASK] > 0.5, out[M.HINT_BIN] < cfg.contact_bins)
  assert (out[M.HINT_POINT] < cfg.object_points).all() and torch.isfinite(out["hint_log_prob"]).all()
  # The proposal ignores the hints already shown.
  td2 = td.clone()
  td2[M.HINT_MASK] = torch.ones_like(td2[M.HINT_MASK])
  assert torch.equal(model.propose(td2)[M.HINT_BIN], out[M.HINT_BIN])
  sampled = model.propose(td, sample=True, generator=torch.Generator().manual_seed(0))
  assert (sampled["hint_log_prob"] <= 1e-6).all()


def test_pose_student_reads_a_bank_with_normals():
  cfg = small_cfg(object_goal_steps=10)
  model = init_model(cfg).eval()
  td = points_batch(points_cfg())
  plain = td.clone().set(M.SHAPE, td[M.SHAPE][..., :3].contiguous())
  torch.testing.assert_close(model.encode_cond(td), model.encode_cond(plain))


def test_rot6_matrix_inverts_rot6():
  g = torch.Generator().manual_seed(0)
  q = random_quat(50, g)
  torch.testing.assert_close(M.rot6_matrix(rot6(q)), matrix_from_quat(q), rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------ labels, hints


def test_next_contact_stays_in_its_clip():
  contact = torch.tensor([[0], [0], [1], [0], [0], [1], [0]], dtype=torch.bool)
  clip_end = torch.tensor([4, 4, 4, 4, 7, 7, 7])  # clips [0, 4) and [4, 7)
  nxt = next_contact(contact, clip_end)[:, 0].tolist()
  assert nxt == [2, 2, 2, -1, 5, 5, -1]


def test_labels_at_reads_each_limbs_own_contact():
  # Two limbs over 40 frames of one clip: limb 0 touches at frame 10, limb 1 at 30.
  contact = torch.zeros(40, 2, dtype=torch.bool)
  contact[10, 0] = contact[30, 1] = True
  point = torch.zeros(40, 2, 3)
  point[10, 0] = torch.tensor([1.0, 0.0, 0.0])
  point[30, 1] = torch.tensor([0.0, 2.0, 0.0])
  nxt = next_contact(contact, torch.full((40,), 40))
  bins, at = labels_at(nxt, point, torch.tensor([0, 10, 25, 31]), 0.02)
  # Frame 0: limb 0 in 0.2 s (bin 1), limb 1 in 0.6 s (bin 3); frame 10: limb 0 now (bin 0), limb 1 in 0.4 s;
  # frame 25: limb 0 none, limb 1 in 0.1 s; frame 31: none ahead for either.
  assert bins.tolist() == [[1, 3], [0, 2], [5, 1], [5, 5]]
  assert at.shape == (4, 2, 3)
  torch.testing.assert_close(at[0], torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]))
  torch.testing.assert_close(at[2], torch.tensor([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]))
  assert at[3].abs().sum() == 0


def test_onset_bins():
  s = torch.tensor([0.0, 0.02, 0.25, 0.26, 0.5, 0.9, 1.0, 1.5, 1.52, 0.3])
  valid = torch.tensor([True] * 9 + [False])
  assert onset_bin(s, valid).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 5, 5]


def test_hint_points_and_jitter():
  g = torch.Generator().manual_seed(0)
  pts = torch.rand(5, 64, 3, generator=g)
  query = pts[:, :4] + 1e-4
  idx = nearest_point(pts, query)
  assert idx.tolist() == [[0, 1, 2, 3]] * 5
  bins = torch.full((5, 4), 2)
  new_idx, new_bins = jitter_hints(pts, idx, bins, 5, radius=0.2, probability=1.0, gen=g)
  assert ((new_bins - bins).abs() == 1).all()
  at = torch.gather(pts, 1, idx[..., None].expand(-1, -1, 3))
  moved = torch.gather(pts, 1, new_idx[..., None].expand(-1, -1, 3))
  d = (moved - at).norm(dim=-1)
  assert (d <= 0.2 + 1e-6).all()
  same_idx, same_bins = jitter_hints(pts, idx, bins, 5, radius=0.2, probability=0.0, gen=g)
  assert torch.equal(same_idx, idx) and torch.equal(same_bins, bins)
  assert MIRROR == (1, 0, 3, 2)


def test_point_noise_spares_the_normals():
  g = torch.Generator().manual_seed(0)
  noise = position_noise((7, 16, 6), 0.005, g, "cpu")
  assert noise[..., :3].abs().max() <= 0.005 and noise[..., :3].abs().max() > 0
  assert torch.equal(noise[..., 3:], torch.zeros(7, 16, 3))


def test_replay_keeps_hints_and_noises_positions_only():
  cfg = points_cfg()
  td = points_batch(cfg)
  bank = torch.cat([torch.rand(3, 2, cfg.object_points, 3), torch.nn.functional.normalize(torch.randn(3, 2, cfg.object_points, 3), dim=-1)], -1)
  variant = torch.tensor([0, 1, 2, 0, 1, 2])
  group = torch.tensor([0, 1, 0, 1, 0, 1])
  cand = torch.arange(cfg.num_bodies)
  row = compact(td, cand, variant, group)
  assert M.HINT_POINT in row.keys() and M.LABEL_POINT in row.keys()
  back = expand(row, cand, cfg.num_bodies, bank, 0.005, torch.Generator().manual_seed(0))
  torch.testing.assert_close(back[M.SHAPE][..., 3:], bank[variant, group][..., 3:])
  assert (back[M.SHAPE][..., :3] - bank[variant, group][..., :3]).abs().max() <= 0.005
  assert torch.equal(back[M.HINT_POINT], td[M.HINT_POINT])


def test_normals_point_out_and_leave_the_fps_choice_alone(tmp_path):
  # A unit cube and a box sticking out of it, as two hulls.
  def cube(lo, hi):
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]  # fmt: skip
    return v, f

  files = []
  for i, (lo, hi) in enumerate((((0, 0, 0), (1, 1, 1)), ((0.8, 0.3, 0.3), (1.5, 0.7, 0.7)))):
    v, f = cube(lo, hi)
    path = tmp_path / f"h{i}.obj"
    path.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
    files.append(str(path))
  with_n = union_surface_points(files, samples=4000, seed=0, normals=True)
  plain = union_surface_points(files, samples=4000, seed=0)
  np.testing.assert_allclose(with_n[:, :3], plain)
  np.testing.assert_allclose(np.linalg.norm(with_n[:, 3:], axis=1), 1.0, rtol=1e-6)
  # On the cube's faces the normal points away from its centre.
  on_cube = (with_n[:, :3] <= 0.799).all(1)
  assert ((with_n[on_cube, :3] - 0.5) * with_n[on_cube, 3:]).sum(1).min() > 0
  a = farthest_point_sample(torch.from_numpy(with_n), 32)
  b = farthest_point_sample(torch.from_numpy(plain), 32)
  torch.testing.assert_close(a[:, :3], b)
