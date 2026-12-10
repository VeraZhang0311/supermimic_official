"""QF3 fine-tuning of the student: the actor-update math (supermimic.learners.qf3), Q_WM's
imagined rollout on a toy world model (supermimic.student.wm_q) and the runner's update on
a synthetic rollout (supermimic.student.qf3; needs mjlab)."""

from __future__ import annotations

import pytest
import torch

from supermimic.learners.qf3 import (
  Qf3Cfg,
  clipped_prediction,
  fm_loss,
  grad_stats,
  q_surrogate,
  transform_q_grad,
)


def test_clipped_prediction_is_qf3s_velocity_form():
  g = torch.Generator().manual_seed(0)
  b, d, alpha = 64, 7, 0.8
  target, eps = torch.randn(b, d, generator=g), torch.randn(b, d, generator=g)
  t = torch.rand(b, 1, generator=g) * 0.98
  x0 = target + 0.6 * torch.randn(b, d, generator=g)
  x_t = (1 - t) * eps + t * target
  u, v = target - eps, (x0 - x_t) / (1 - t)
  qf3 = x_t + (1 - t) * (u + (v - u).clamp(-alpha, alpha))
  a_hat = clipped_prediction(x0, target, t, alpha)
  torch.testing.assert_close(a_hat, qf3)
  assert ((a_hat - target).abs() <= (1 - t) * alpha + 1e-6).all()


def test_clip_passes_no_gradient_where_it_binds():
  target = torch.zeros(1, 4)
  t = torch.full((1, 1), 0.5)
  x0 = torch.tensor([[0.1, -0.2, 0.9, -3.0]], requires_grad=True)
  clipped_prediction(x0, target, t, alpha=1.0).sum().backward()  # bound 0.5
  torch.testing.assert_close(x0.grad, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))


def test_fm_loss_forms():
  x0, target = torch.tensor([[1.0, 3.0]]), torch.tensor([[0.0, 1.0]])
  t = torch.tensor([[0.5]])
  torch.testing.assert_close(fm_loss(x0, target, t, "x0"), torch.tensor([2.5]))
  torch.testing.assert_close(fm_loss(x0, target, t, "velocity"), torch.tensor([10.0]))
  with pytest.raises(ValueError):
    fm_loss(x0, target, t, "eps")


def test_surrogate_gradient_is_minus_the_q_gradient():
  best = torch.tensor([[0.3, -0.1, 0.5]])
  a = torch.tensor([[0.0, 0.2, 0.1]], requires_grad=True)
  q = -((a - best) ** 2).sum(-1)
  (g,) = torch.autograd.grad(q.sum(), a)
  a2 = a.detach().clone().requires_grad_(True)
  q_surrogate(a2, g).sum().backward()
  torch.testing.assert_close(a2.grad, -g)
  g2, extra = transform_q_grad(g, "none")
  assert g2 is g and extra == {}
  with pytest.raises(ValueError):
    transform_q_grad(g, "cap")
  stats = grad_stats(torch.tensor([[3.0, 4.0], [0.0, 1.0], [0.0, 2.0]]))
  assert stats["q_grad_median"] == 2.0 and stats["q_grad_max_over_median"] == 2.5


# ------------------------------------------------------------------ Q_WM on a toy world model


class _ToyWM:
  """x' = x + a, reward -|x'|^2, termination probability 0.1 sigmoid(sum x')."""

  def reset(self, start):
    self.x = start["state"]
    return {"x": self.x, "critic": self.x}

  def step(self, a):
    self.x = self.x + a
    obs = {"x": self.x, "critic": self.x}
    return obs, -(self.x**2).sum(-1), 0.1 * torch.sigmoid(self.x.sum(-1))


class _Replay:
  """An actor that plays back given actions in order."""

  def __init__(self, actions):
    self.actions, self.k = actions, 0

  def __call__(self, obs):
    self.k += 1
    return self.actions[self.k - 1]


def _q(action, actor, continuation_grad=True, start=None):
  from supermimic.student.wm_q import imagine_q

  start = start if start is not None else {"state": torch.tensor([[0.5, -1.0], [2.0, 0.3]], dtype=torch.float64)}

  def critic(x):
    return -(x**2).sum(-1, keepdim=True)

  return imagine_q(_ToyWM(), actor, critic, start, action, 5, 0.9, True, 1e9, continuation_grad)


def test_q_wm_gradient_is_the_closed_loop_total_derivative():
  pytest.importorskip("mjlab")

  def actor(obs):
    return -0.5 * obs["x"]

  a = torch.tensor([[0.2, 0.1], [-0.3, 0.4]], dtype=torch.float64, requires_grad=True)
  (g,) = torch.autograd.grad(_q(a, actor).sum(), a)
  h, fd = 1e-6, torch.zeros_like(g)
  for i in range(2):
    e = torch.zeros(2, 2, dtype=torch.float64)
    e[:, i] = h
    fd[:, i] = (_q(a.detach() + e, actor) - _q(a.detach() - e, actor)) / (2 * h)
  torch.testing.assert_close(g, fd, rtol=1e-6, atol=1e-8)


def test_q_wm_without_continuation_gradient_holds_the_later_actions():
  pytest.importorskip("mjlab")
  a = torch.tensor([[0.2, 0.1], [-0.3, 0.4]], dtype=torch.float64)
  recorded = []

  def actor(obs):
    out = -0.5 * obs["x"]
    recorded.append(out.detach())
    return out

  _q(a, actor)
  a_req = a.clone().requires_grad_(True)
  (g,) = torch.autograd.grad(_q(a_req, actor, continuation_grad=False).sum(), a_req)
  later = recorded[:4]
  h, fd = 1e-6, torch.zeros_like(g)
  for i in range(2):
    e = torch.zeros(2, 2, dtype=torch.float64)
    e[:, i] = h
    fd[:, i] = (_q(a + e, _Replay(later)) - _q(a - e, _Replay(later))) / (2 * h)
  torch.testing.assert_close(g, fd, rtol=1e-6, atol=1e-8)
  (g_total,) = torch.autograd.grad(_q(a_req, lambda o: -0.5 * o["x"]).sum(), a_req)
  assert not torch.allclose(g, g_total)


def test_q_wm_needs_a_step():
  pytest.importorskip("mjlab")
  from supermimic.student.wm_q import imagine_q

  with pytest.raises(ValueError):
    imagine_q(_ToyWM(), None, None, {"state": torch.zeros(1, 2)}, torch.zeros(1, 2), 0, 0.9, True, 1.0)


def test_dynamics_layout_reads_widths_and_in_flight_command():
  pytest.importorskip("mjlab")
  from supermimic.models import build_mlp
  from supermimic.student.wm_q import dynamics_layout

  for extra, expect in ((0, False), (3, True)):
    mlp = build_mlp(10 + 3 + 2 + extra, (16, 8), 5)
    state = {f"mlp.{k}": v for k, v in mlp.state_dict().items()} | {"action_scale": torch.ones(3)}
    assert dynamics_layout(state, 10, 3, 2) == ((16, 8), expect)
  with pytest.raises(ValueError):
    dynamics_layout({f"mlp.{k}": v for k, v in build_mlp(11, (4,), 5).state_dict().items()}, 10, 3, 2)


# ------------------------------------------------------------------------- runner update


class _FakeQ:
  """Q(s, a) = -|a - s[:, :A]|^2: the start state carries the best action."""

  keys = ("state",)

  def value_and_grad(self, start, action):
    a = action.detach().requires_grad_(True)
    with torch.enable_grad():
      q = -((a - start["state"][:, : a.shape[1]]) ** 2).sum(-1)
      (g,) = torch.autograd.grad(q.sum(), a)
    return q.detach(), g


def _runner(cfg: Qf3Cfg, n: int = 8, steps: int = 3):
  """A ``Qf3Runner`` without an env: a small student, the fake Q and a synthetic rollout."""
  pytest.importorskip("mjlab")
  from supermimic.student import model as M
  from supermimic.student import qf3 as Q
  from supermimic.student.condition import compact
  from supermimic.student.replay import DaggerReplay
  from tests.test_student_model import batch, init_model, small_cfg

  mcfg = small_cfg()
  student = init_model(mcfg)
  runner = object.__new__(Q.Qf3Runner)
  runner.cfg = Q.Qf3RunnerCfg(num_envs=n, qf3=cfg)
  runner.device, runner.model_cfg, runner.student = "cpu", mcfg, student
  runner.candidates = torch.tensor([30, 31, 32, 0, 1])
  runner.shape_points = torch.randn(2, mcfg.object_points, 3)
  runner.wm_q = _FakeQ()
  runner.optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
  runner.replay = DaggerReplay(64, runner.cfg.inputs.mode_probabilities, "cpu", seed=3)
  runner.gen = torch.Generator().manual_seed(0)
  runner.iteration, runner.actor_updates = 0, 0
  rows = []
  g = torch.Generator().manual_seed(1)
  for step in range(steps):
    td = batch(mcfg, b=n, seed=step)
    variant = torch.arange(n) % 2
    td[M.SHAPE] = runner.shape_points[variant]
    td[M.MODE] = torch.arange(n) % 3
    row = compact(td, runner.candidates, variant)
    row[M.EXPERT_ACTION] = torch.randn(n, mcfg.action_dim, generator=g)
    row[Q.ACTION] = torch.randn(n, mcfg.action_dim, generator=g)
    row[Q.VALID] = torch.ones(n, dtype=torch.bool)
    row[Q.WM_PREFIX + "state"] = torch.randn(n, mcfg.action_dim + 4, generator=g)
    rows.append(row)
  return runner, torch.cat(rows, dim=0)


def _grads(module):
  return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in module.parameters()]


@pytest.mark.parametrize("target", ["buffer", "teacher"])
def test_chunk_loss_is_minus_q_of_the_clipped_prediction_plus_flow_matching(target):
  cfg = Qf3Cfg(target=target, clip_alpha=0.5, fm_weight=0.7, q_weight=1.3, fm_loss="velocity")
  runner, rollout = _runner(cfg)
  from supermimic.student import model as M
  from supermimic.student import qf3 as Q

  part = rollout[:16]
  runner.gen.manual_seed(5)
  runner.student.zero_grad()
  stats = runner._chunk_backward(part, rows=16)
  got = _grads(runner.student)
  assert {"fm_loss", "clip_fraction", "q_mean", "q_grad_median", "q_over_fm"} <= set(stats)

  # The same draws, with -Q(s, a_hat) back-propagated directly.
  runner.gen.manual_seed(5)
  runner.student.zero_grad()
  feat = runner._features(runner._expand(part))
  tgt = (part[Q.ACTION] if target == "buffer" else part[M.EXPERT_ACTION]).float()
  eps = torch.randn(tgt.shape, generator=runner.gen)
  t = runner.student.flow_times((len(tgt), 1), "cpu", runner.gen)
  x0 = runner.student.head_x0(feat, (1 - t) * eps + t * tgt, t)
  a_hat = clipped_prediction(x0, tgt, t, cfg.clip_alpha)
  q = -((a_hat - part[Q.WM_PREFIX + "state"][:, : tgt.shape[1]]) ** 2).sum(-1)
  loss = (cfg.fm_weight * fm_loss(x0, tgt, t, "velocity") - cfg.q_weight * q).sum() / 16
  loss.backward()
  for a, b in zip(got, _grads(runner.student), strict=True):
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_update_steps_the_student_and_fills_the_replay():
  runner, rollout = _runner(Qf3Cfg(batch_size=16, chunk_size=8, updates_per_iteration=2))
  before = [p.detach().clone() for p in runner.student.parameters()]
  out = runner.update(rollout)
  assert runner.actor_updates == 2 and runner.replay.count == len(rollout)
  assert {"grad_norm", "fm_loss", "q_mean", "clip_fraction"} <= set(out)
  assert any(not torch.equal(a, b) for a, b in zip(before, runner.student.parameters(), strict=True))
  # Flow matching alone (q_weight 0) never calls the world model.
  runner2, rollout2 = _runner(Qf3Cfg(batch_size=16, chunk_size=8, q_weight=0.0))
  runner2.wm_q = None
  out2 = runner2.update(rollout2)
  assert "q_mean" not in out2 and runner2.actor_updates == 2


def test_dashboard_and_config():
  pytest.importorskip("mjlab")
  from supermimic.student import qf3 as Q

  dash = Q.qf3_train_dashboard({"q_mean": 1.0, "fm_loss": 0.1, "mean_HOI_reward": 2.0}, {"mode/dense/success_rate": 0.5})
  assert dash["qf3/q"] == 1.0 and dash["train/reward"] == 2.0 and dash["episodes/success_dense"] == 0.5
  config = Q.wandb_config(Q.Qf3RunnerCfg())
  assert config["target"] == "buffer" and config["horizon"] == 32
  assert Q.Qf3RunnerCfg().wandb_project == "supermimic_hoi_qf3"
