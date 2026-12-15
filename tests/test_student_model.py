"""The flow-matching student network (supermimic.student.model)."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from supermimic.student import model as M


def small_cfg(**kw) -> M.StudentModelCfg:
  return M.StudentModelCfg(
    d_model=32, encoder_num_layers=2, encoder_num_heads=4, encoder_ffn_dim=64, head_hidden_dims=(32, 32),
    object_points=16, **kw,
  )  # fmt: skip


def batch(cfg: M.StudentModelCfg, b: int = 6, seed: int = 0) -> TensorDict:
  g = torch.Generator().manual_seed(seed)
  k, nb, h, w = cfg.num_times, cfg.num_bodies, cfg.keyframe_history, cfg.num_waypoints
  r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
  proprio = r(b, cfg.proprio_steps, cfg.proprio_dim)
  proprio[:, :3] = 0.0  # startup padding
  td = {
    M.PROPRIO: proprio,
    M.DENSE: r(b, k, cfg.dense_dim),
    M.DENSE_MASK: torch.zeros(b, k),
    M.CART: r(b, k, nb, 12),
    M.CART_MASK: torch.zeros(b, k, nb, 3),
    M.COND_TIMES: torch.rand(b, k, generator=g),
    M.WAYPOINTS: r(b, w, 4),
    M.WAYPOINT_TIMES: torch.rand(b, w, generator=g),
    M.WAYPOINT_MASK: torch.zeros(b, w),
    M.OBJECT_HISTORY: r(b, cfg.object_history_steps, 9),
    M.KEYFRAME_OBJECT: r(b, 9),
    M.KEYFRAME_OBJECT_MASK: torch.zeros(b, 1),
    M.KEYFRAME_TIME: torch.rand(b, 1, generator=g),
    M.PAST_OBJECT: r(b, h, 9),
    M.PAST_OBJECT_MASK: torch.zeros(b, h),
    M.PAST_OBJECT_TIME: -torch.rand(b, h, generator=g),
    M.SHAPE: r(b, cfg.object_points, 3),
  }
  td[M.DENSE_MASK][0] = 1.0  # world 0 dense
  td[M.CART_MASK][1, :, 30, :2] = 1.0  # world 1 vr3pt (head)
  td[M.CART_MASK][2, 0, 31, 0] = 1.0  # world 2 planner hand + root + object
  td[M.WAYPOINT_MASK][2, 0] = 1.0
  td[M.KEYFRAME_OBJECT_MASK][2] = 1.0
  if h:
    td[M.PAST_OBJECT_MASK][2, 0] = 1.0
  if cfg.object_goal_steps:
    ng = cfg.object_goal_steps
    td[M.OBJECT_GOAL] = r(b, ng, 9)
    td[M.OBJECT_GOAL_TIMES] = torch.linspace(0.02, 3.0, ng).expand(b, ng).clone()
    td[M.OBJECT_GOAL_MASK] = torch.zeros(b, ng)
    td[M.OBJECT_GOAL_MASK][3] = 1.0  # world 3 object mode
  return TensorDict(td, batch_size=[b])


def init_model(cfg: M.StudentModelCfg) -> M.FlowStudent:
  torch.manual_seed(0)
  model = M.FlowStudent(cfg)
  # Move the zero-initialized embeddings and head off zero, so the tests see every path.
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith(("embed", "embedding", "embeddings")) or "body_embed" in name or name.startswith("head."):
        p.normal_(0.0, 0.1)
  return model


def test_zero_initialized_head_starts_at_the_noise():
  """x0_hat = a_t at initialization, so the zero-noise sampler returns 0 exactly."""
  cfg = small_cfg()
  model = M.FlowStudent(cfg)
  td = batch(cfg)
  assert torch.equal(model.act(td), torch.zeros(6, cfg.action_dim))
  a_t = torch.randn(6, cfg.action_dim)
  assert torch.equal(model.x0_pred(td, a_t, torch.rand(6, 1)), a_t)


def test_shapes_and_determinism():
  cfg = small_cfg()
  model = init_model(cfg).eval()
  td = batch(cfg)
  a = model.act(td)
  assert a.shape == (6, cfg.action_dim) and torch.isfinite(a).all()
  assert torch.equal(a, model.act(td))
  assert model.encode_cond(td).shape == (6, cfg.d_model)
  torch.manual_seed(0)
  noisy = model.act(td, noise_scale=1.0)
  torch.manual_seed(0)
  z = torch.randn(6, cfg.action_dim)  # the start act() draws, before init_noise_scale
  assert torch.allclose(noisy, model(td.clone(False).set(M.INIT_NOISE, z / cfg.init_noise_scale)))
  assert not torch.equal(noisy, a)


def test_hidden_inputs_do_not_change_the_feature():
  """Padded tokens (hidden dense slots, cartesian pairs, waypoints, object keyframes)
  and padded startup proprio frames carry no information."""
  cfg = small_cfg()
  model = init_model(cfg).eval()
  td = batch(cfg)
  ref = model.encode_cond(td)
  other = td.clone()
  g = torch.Generator().manual_seed(1)
  visible_dense = other[M.DENSE_MASK].bool()
  other[M.DENSE] = torch.where(visible_dense[..., None], other[M.DENSE], torch.randn(other[M.DENSE].shape, generator=g))
  vis_cart = other[M.CART_MASK].repeat_interleave(torch.tensor(M.BLOCK_WIDTHS), dim=-1).bool()
  other[M.CART] = torch.where(vis_cart, other[M.CART], torch.randn(other[M.CART].shape, generator=g))
  vis_wp = other[M.WAYPOINT_MASK].bool()
  other[M.WAYPOINTS] = torch.where(vis_wp[..., None], other[M.WAYPOINTS], torch.randn(other[M.WAYPOINTS].shape, generator=g))
  other[M.WAYPOINT_TIMES] = torch.where(vis_wp, other[M.WAYPOINT_TIMES], torch.rand(vis_wp.shape, generator=g))
  vis_kf = other[M.KEYFRAME_OBJECT_MASK].bool()
  other[M.KEYFRAME_OBJECT] = torch.where(vis_kf, other[M.KEYFRAME_OBJECT], torch.randn(6, 9, generator=g))
  vis_past = other[M.PAST_OBJECT_MASK].bool()
  other[M.PAST_OBJECT] = torch.where(vis_past[..., None], other[M.PAST_OBJECT], torch.randn(6, 2, 9, generator=g))
  # Times of hidden dense slots and cartesian slots without a visible pair do not matter either.
  times = other[M.COND_TIMES].clone()
  times[3:, :] = torch.rand(3, cfg.num_times, generator=g)
  other[M.COND_TIMES] = times
  torch.testing.assert_close(model.encode_cond(other), ref, rtol=1e-5, atol=1e-5)


def test_visible_inputs_change_the_feature():
  cfg = small_cfg()
  model = init_model(cfg).eval()
  td = batch(cfg)
  ref = model.encode_cond(td)
  for key, world in ((M.DENSE, 0), (M.CART, 1), (M.WAYPOINTS, 2), (M.KEYFRAME_OBJECT, 2), (M.OBJECT_HISTORY, 4)):
    other = td.clone()
    other[key] = other[key] + 1.0
    changed = (model.encode_cond(other) - ref).abs().amax(-1) > 1e-6
    assert bool(changed[world]), key


def test_loss_backward_and_condition_dropout_spares_sensed_inputs():
  cfg = small_cfg(train_condition_dropout=0.5)
  model = init_model(cfg).train()
  td = batch(cfg)
  target = torch.randn(6, cfg.action_dim)
  loss, info = model.loss(td, target)
  loss.backward()
  assert torch.isfinite(loss) and info["x0_err"] > 0
  groups = {model.parameter_group(n) for n, p in model.named_parameters() if p.grad is not None}
  assert groups == set(M.GROUP_PREFIXES) - {"contact"}  # the pose students have no hints
  assert M.OBJECT_HISTORY not in cfg.condition_mask_keys and M.PROPRIO not in cfg.condition_mask_keys


def test_running_mean_std_matches_the_batch_moments():
  rms = M.RunningMeanStd((3,), clamp=None)
  x = torch.randn(1000, 3) * torch.tensor([1.0, 2.0, 0.5]) + torch.tensor([3.0, -1.0, 0.0])
  for part in x.split(137):
    rms.record(part)
  # The prior (mean 0, var 1, count 1) weighs one sample.
  n = len(x)
  mean = x.double().sum(0) / (n + 1)
  torch.testing.assert_close(rms.mean, mean, rtol=1e-6, atol=1e-6)
  torch.testing.assert_close(rms.var.float(), x.var(0, unbiased=False), rtol=0.02, atol=0.02)
  assert int(rms.count) == n + 1
  torch.testing.assert_close(rms.normalize(x).mean(0), torch.zeros(3), rtol=0, atol=0.02)


def test_arm_d_has_no_shape_token():
  cfg = small_cfg(use_shape=False, keyframe_history=0)
  model = init_model(cfg).eval()
  td = batch(cfg)
  del td[M.SHAPE]
  td = td.exclude(M.PAST_OBJECT, M.PAST_OBJECT_MASK, M.PAST_OBJECT_TIME)
  assert model.act(td).shape == (6, cfg.action_dim)
  assert not hasattr(model, "object_point_mlp")


def test_object_goal_tokens():
  """Object mode: hidden goal tokens carry nothing, visible ones (poses and their
  times) change the feature of their world only, and every parameter trains."""
  cfg = small_cfg(object_goal_steps=10)
  model = init_model(cfg).eval()
  assert model.object_type_embeddings.shape[0] == 4
  assert {M.OBJECT_GOAL, M.OBJECT_GOAL_TIMES, M.OBJECT_GOAL_MASK} <= set(model.in_keys)
  td = batch(cfg)
  ref = model.encode_cond(td)
  other = td.clone()
  hidden = ~other[M.OBJECT_GOAL_MASK].bool()
  other[M.OBJECT_GOAL] = torch.where(hidden[..., None], torch.randn(6, 10, 9), other[M.OBJECT_GOAL])
  other[M.OBJECT_GOAL_TIMES] = torch.where(hidden, torch.rand(6, 10), other[M.OBJECT_GOAL_TIMES])
  torch.testing.assert_close(model.encode_cond(other), ref, rtol=1e-5, atol=1e-5)
  for key in (M.OBJECT_GOAL, M.OBJECT_GOAL_TIMES):
    other = td.clone()
    other[key] = other[key] + 0.5
    changed = (model.encode_cond(other) - ref).abs().amax(-1) > 1e-6
    assert changed.tolist() == [False, False, False, True, False, False], key
  model.train()
  loss, _ = model.loss(td, torch.randn(6, cfg.action_dim))
  loss.backward()
  assert model.object_type_embeddings.grad[3].abs().sum() > 0
  assert M.OBJECT_GOAL_MASK in cfg.condition_mask_keys


def test_three_mode_students_have_no_goal_tokens():
  cfg = small_cfg()
  model = init_model(cfg)
  assert cfg.object_goal_steps == 0 and model.object_type_embeddings.shape[0] == 3
  assert M.OBJECT_GOAL not in model.in_keys
