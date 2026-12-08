"""FPO++ fine-tuning of the student: the objective (supermimic.learners.fpo) and the
runner's update on a synthetic rollout (supermimic.student.fpo; needs mjlab)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from supermimic.learners.fpo import (
  T_MAX,
  T_MIN,
  FpoCfg,
  clamp_ste,
  fpo_surrogate,
  mlp_dims,
  normalize_advantages,
  pair_loss,
  probe_shift,
  uniform_flow_times,
  widen_first_layer,
)


def _grad(old, new, adv, cfg):
  new = new.clone().requires_grad_(True)
  loss, stats = fpo_surrogate(old, new, adv, cfg)
  loss.sum().backward()
  return loss.detach(), new.grad, stats


def test_equal_losses_give_ratio_one_and_the_advantage_sign():
  cfg = FpoCfg()
  old = torch.full((4, 3), 0.05)
  adv = torch.tensor([1.0, -1.0, 2.0, -0.5])
  loss, grad, stats = _grad(old, old.clone(), adv, cfg)
  torch.testing.assert_close(loss, -adv[:, None].expand(4, 3))
  # Minimizing raises the likelihood (lowers the flow loss) of positive-advantage actions
  # and lowers it for negative ones: d loss / d l_new = A at ratio 1.
  torch.testing.assert_close(grad, adv[:, None].expand(4, 3))
  assert float(stats["ratio_dev"]) == 0.0 and float(stats["clip_fraction"]) == 0.0


def test_positive_advantage_is_clipped_like_ppo():
  cfg = FpoCfg(clip=0.01)
  old = torch.full((1, 2), 0.05)
  new = old - torch.tensor([[0.005, 0.02]])  # ratios e^0.005 (inside) and e^0.02 (past 1 + clip)
  _, grad, stats = _grad(old, new, torch.tensor([1.0]), cfg)
  assert grad[0, 0] > 0 and grad[0, 1] == 0
  assert float(stats["clip_fraction"]) == 0.5


def test_negative_advantage_is_pulled_to_one_minus_clip():
  """SPO's term peaks at ratio 1 - clip for A < 0: no gradient there, and back toward it
  from either side (no hard clip)."""
  cfg = FpoCfg(clip=0.01)
  old = torch.zeros(1, 3)
  ratios = torch.tensor([[1.0 - 0.01, 0.95, 1.05]])
  new = -torch.log(ratios)
  _, grad, _ = _grad(old, new, torch.tensor([-1.0]), cfg)
  assert abs(float(grad[0, 0])) < 1e-5
  assert grad[0, 1] > 0 and grad[0, 2] < 0  # raise l_new (lower the ratio) above 1 - clip, lower it below


def test_trust_region_modes():
  old = torch.zeros(2, 1)
  new = torch.full((2, 1), -0.05)  # ratio e^0.05
  adv = torch.tensor([1.0, -1.0])
  ppo, _, _ = _grad(old, new, adv, FpoCfg(trust_region="ppo"))
  spo, _, _ = _grad(old, new, adv, FpoCfg(trust_region="spo"))
  aspo, _, _ = _grad(old, new, adv, FpoCfg(trust_region="aspo"))
  assert torch.equal(aspo[0], ppo[0]) and torch.equal(aspo[1], spo[1])
  with pytest.raises(ValueError):
    fpo_surrogate(old, new, adv, FpoCfg(trust_region="trpo"))


def test_clamps():
  x = torch.tensor([1.0, 5.0], requires_grad=True)
  y = clamp_ste(x, 3.0)
  assert torch.equal(y.detach(), torch.tensor([1.0, 3.0]))
  y.sum().backward()
  assert torch.equal(x.grad, torch.ones(2))  # straight through
  cfg = FpoCfg(loss_clamp=3.0, diff_clamp=3.0)
  old = torch.tensor([[10.0, 0.1]])
  new = torch.tensor([[5.0, 0.1]])
  loss, grad, stats = _grad(old, new, torch.tensor([1.0]), cfg)
  assert grad[0, 0] == 0  # a clamped new loss has no gradient
  assert float(stats["loss_clamped"]) == 0.5


def test_normalize_advantages():
  adv = torch.cat([torch.randn(1000), torch.tensor([1e3])])
  out = normalize_advantages(adv, 5.0)
  assert out.abs().max() <= 5.0 and abs(float(out[:-1].mean())) < 0.2


def test_pair_loss_and_uniform_times():
  t = uniform_flow_times((4000, 2, 1), "cpu", torch.Generator().manual_seed(0))
  assert float(t.min()) >= T_MIN and float(t.max()) <= T_MAX and abs(float(t.mean()) - 0.5) < 0.02
  x0 = torch.rand(4000, 2)
  assert torch.equal(pair_loss(x0, t, "x0"), x0)
  # an x0 model's velocity error is its x0 error / (1 - t): the squared loss / (1 - t)^2
  assert torch.allclose(pair_loss(x0, t, "velocity"), x0 / (1.0 - t[..., 0]).square())
  with pytest.raises(ValueError):
    pair_loss(x0, t, "score")


def test_probe_shift_bins_the_loss_change_by_flow_time():
  t = torch.tensor([[0.1, 0.6], [0.95, 0.3]])[..., None]
  before = {"a0": torch.zeros(2, 3), "sample": torch.zeros(2, 3), "x0_loss": torch.zeros(2, 2)}
  after = {"a0": torch.full((2, 3), 0.1), "sample": torch.full((2, 3), 0.2),
           "x0_loss": torch.tensor([[0.01, -0.02], [0.004, 0.03]])}  # fmt: skip
  out = probe_shift(before, after, t)
  assert out["shift_a0"] == pytest.approx(0.01) and out["shift_sample"] == pytest.approx(0.04)
  assert out["dloss_x0_noisy"] == pytest.approx(0.02)  # t 0.1 and 0.3
  assert out["dloss_x0_mid"] == pytest.approx(0.02) and out["dloss_x0_clean"] == pytest.approx(0.004)
  assert out["dloss_vel_clean"] == pytest.approx(0.004 / 0.05**2)


def _mlp(widths):
  layers, prev = [], widths[0]
  for h in widths[1:-1]:
    layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU()]
    prev = h
  layers.append(nn.Linear(prev, widths[-1]))
  return nn.Sequential(*layers)


def test_widened_critic_ignores_the_new_inputs():
  torch.manual_seed(0)
  old = _mlp((10, 16, 8, 1))
  state = old.state_dict()
  assert mlp_dims(state) == (10, (16, 8), 1)
  new = _mlp((13, 16, 8, 1))
  new.load_state_dict(widen_first_layer(state, 3))
  x = torch.randn(5, 10)
  extra = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 0, 1]), 3).float()
  torch.testing.assert_close(new(torch.cat([x, extra], -1)), old(x))


# ------------------------------------------------------------- runner (cluster)


def _runner(cfg: FpoCfg, n: int = 8, steps: int = 3):
  """An ``FpoRunner`` without an env, a small student and critic, and a synthetic rollout
  whose old losses come from the student itself, as ``collect`` stores them."""
  pytest.importorskip("mjlab")
  from tensordict import TensorDict

  from supermimic.student import fpo as F
  from supermimic.student import model as M
  from supermimic.student.condition import compact
  from tests.test_student_model import batch, init_model, small_cfg

  mcfg = small_cfg()
  student = init_model(mcfg)
  runner = object.__new__(F.FpoRunner)
  runner.cfg = F.FpoRunnerCfg(num_envs=n, fpo=cfg)
  runner.device, runner.model_cfg, runner.student = "cpu", mcfg, student
  runner.candidates = torch.tensor([30, 31, 32, 0, 1])
  runner.shape_points = torch.randn(2, mcfg.object_points, 3)
  runner.critic = _mlp((12, 16, 1))
  runner.actor_optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
  runner.critic_optimizer = torch.optim.AdamW(runner.critic.parameters(), lr=1e-3)
  runner.gen = torch.Generator().manual_seed(0)
  runner.probe_gen = torch.Generator().manual_seed(2)
  runner.iteration, runner.actor_updates = 0, 0
  rows = []
  g = torch.Generator().manual_seed(1)
  for step in range(steps):
    td = batch(mcfg, b=n, seed=step)
    variant = torch.arange(n) % 2
    td[M.SHAPE] = runner.shape_points[variant]
    td[M.MODE] = torch.arange(n) % 3
    with torch.no_grad():
      feat = runner._features(td)
      action = student.sample(feat, torch.randn(n, mcfg.action_dim, generator=g), 10)
      noise = torch.randn(n, cfg.samples_per_action, mcfg.action_dim, generator=g)
      shape = (n, cfg.samples_per_action, 1)
      t = uniform_flow_times(shape, "cpu", g) if cfg.ratio_times == "uniform" else student.flow_times(shape, "cpu", g)
      old = pair_loss(student.sample_losses(feat, action, noise, t), t, cfg.ratio_loss)
    row = compact(td, runner.candidates, variant)
    row[M.EXPERT_ACTION] = torch.randn(n, mcfg.action_dim, generator=g)
    row[F.ACTION], row[F.OLD_LOSS], row[F.CFM_NOISE], row[F.CFM_T] = action, old, noise, t
    row[F.CRITIC_OBS] = torch.randn(n, 12, generator=g)
    row[F.VALID] = torch.ones(n, dtype=torch.bool)
    rows.append(row)
  rollout = torch.cat(rows, dim=0)
  rollout["advantages"] = torch.randn(n * steps, generator=g)
  rollout["returns"] = torch.randn(n * steps, generator=g)
  rollout["values"] = torch.zeros(n * steps)
  dones = torch.zeros(steps, n, dtype=torch.bool)
  dones[0, 0] = True
  runner._caps_first = torch.nonzero(~dones[:-1].flatten()).flatten()
  assert isinstance(rollout, TensorDict)
  return runner, rollout


def _params(module):
  return [p.detach().clone() for p in module.parameters()]


def test_critic_warmup_keeps_the_actor():
  runner, rollout = _runner(FpoCfg(critic_warmup=1, epochs=2, num_minibatches=2, chunk_size=5))
  actor, critic = _params(runner.student), _params(runner.critic)
  logs = runner.update(rollout)
  assert logs["actor_frozen"] == 1.0 and "surrogate" not in logs and "shift_a0" not in logs
  assert all(torch.equal(a, b) for a, b in zip(actor, _params(runner.student), strict=True))
  assert not all(torch.equal(a, b) for a, b in zip(critic, _params(runner.critic), strict=True))


def test_actor_update_starts_at_ratio_one_and_moves_the_student():
  runner, rollout = _runner(FpoCfg(critic_warmup=0, epochs=2, num_minibatches=2, chunk_size=5))
  actor = _params(runner.student)
  logs = runner.update(rollout)
  # The stored losses were the student's own: before the first step every ratio is 1
  # (also through compact / expand of the stored observations).
  assert logs["ratio_dev_first"] < 1e-5
  assert logs["actor_frozen"] == 0.0 and runner.actor_updates == 4
  assert all(k in logs for k in ("surrogate", "clip_fraction", "approx_kl", "grad_norm", "value_loss"))
  assert not all(torch.equal(a, b) for a, b in zip(actor, _params(runner.student), strict=True))


def test_velocity_ratio_shuffled_advantages_and_probe():
  cfg = FpoCfg(critic_warmup=0, epochs=2, num_minibatches=2, chunk_size=5, ratio_loss="velocity",
               ratio_times="uniform", shuffle_advantages=True, probe_rows=6)  # fmt: skip
  runner, rollout = _runner(cfg)
  logs = runner.update(rollout)
  assert logs["ratio_dev_first"] < 1e-5  # the stored losses are the velocity ones too
  assert logs["shift_a0"] > 0 and logs["shift_sample"] > 0
  assert any(k.startswith("dloss_x0_") for k in logs) and any(k.startswith("dloss_vel_") for k in logs)
  runner, rollout = _runner(replace(cfg, probe_rows=0))
  assert "shift_a0" not in runner.update(rollout)


def test_negated_advantages_flip_the_first_step():
  cfg = FpoCfg(critic_warmup=0, epochs=1, num_minibatches=1, chunk_size=24, probe_rows=0)
  grads = []
  for negate in (False, True):
    runner, rollout = _runner(replace(cfg, negate_advantages=negate))
    runner.update(rollout)  # one actor step; its (clipped) gradient stays in .grad
    grads.append(torch.cat([p.grad.flatten() for p in runner.student.parameters() if p.grad is not None]))
  # At ratio 1 the ASPO gradient is odd in the advantage: the two gradients are opposite.
  assert float(grads[0].norm()) > 0
  assert float(torch.nn.functional.cosine_similarity(grads[0], grads[1], dim=0)) < -0.999


def test_caps_and_teacher_switches():
  cfg = FpoCfg(critic_warmup=0, epochs=1, num_minibatches=1, chunk_size=8, caps_weight=1.0, caps_pairs=6,
               teacher_weight=0.5)  # fmt: skip
  runner, rollout = _runner(cfg)
  logs = runner.update(rollout)
  assert logs["caps_loss"] > 0 and logs["teacher_loss"] > 0
  runner, rollout = _runner(replace(cfg, caps_weight=0.0, teacher_weight=0.0))
  logs = runner.update(rollout)
  assert "caps_loss" not in logs and "teacher_loss" not in logs


def test_dashboard_sections_and_counts():
  pytest.importorskip("mjlab")
  from supermimic.student import fpo as F

  row = {}
  for i, m in enumerate(("dense", "vr3pt", "planner")):
    g = f"Eval/{m}/all"
    row |= {f"{g}/clips": 84.0, f"{g}/unscored_clips": 0.0, f"{g}/body_and_object_pose_pass_rate": 0.5 + 0.1 * i,
            f"{g}/body_and_object_position_pass_rate": 0.6, f"{g}/phc_pass_rate": 0.9, f"{g}/body_err_m/mean": 0.1,
            f"{g}/object_pos_err_m/mean": 0.12, f"{g}/fell_rate": 0.0, f"{g}/action_rate_l2": 0.4,
            f"{g}/action_spread": 0.2, f"{g}/mean_reward": 7.0, f"{g}/object_pose_pass_rate": 0.5}  # fmt: skip
  dash = F.fpo_eval_dashboard(row, {"dense": 0.3})
  assert set(k.split("/")[0] for k in dash) == {"eval_pass", "eval_error", "eval_smooth"}
  assert len(dash) == 3 * len(F.EVAL_PANELS) + 1
  assert dash["eval_pass/joint_dense"] == pytest.approx(42.0) and dash["eval_pass/joint_planner"] == pytest.approx(58.8)
  assert dash["eval_pass/phc_vr3pt"] == pytest.approx(0.9) and dash["eval_smooth/reward_gap_dense"] == 0.3
  assert list(dash)[:3] == ["eval_pass/joint_dense", "eval_pass/joint_vr3pt", "eval_pass/joint_planner"]
  mean = {"mean_HOI_reward": 7.0, "action_teacher_MSE": 0.1, "action_rate_l2": 1.6, "noise_dev": 0.2,
          "iteration_s": 50.0, "value_loss": 1.0, "explained_variance": 0.9, "cfm_loss": 0.08,
          "shift_a0": 1e-4, "dloss_x0_mid": 0.002}  # fmt: skip
  outcomes = {"mode/dense/success_rate": 0.9, "fail_dense/fall": 0.01, "fail_dense/tracking": 0.09,
              "fail_dense/bounds": 0.0, "mode/dense/episodes": 100}  # fmt: skip
  train = F.fpo_train_dashboard(mean, outcomes)
  assert set(k.split("/")[0] for k in train) == {"train", "fpo", "episodes"}
  assert "fpo/surrogate" not in train and "fpo/value_loss" in train  # the actor's charts start after the warm-up
  assert train["fpo/shift_a0"] == 1e-4 and not any("dloss" in k for k in train)  # dloss_*: progress.jsonl only
  assert set(k for k in train if k.startswith("episodes/")) == {
    "episodes/success_dense", "episodes/fall_dense", "episodes/object_lost_dense"
  }
  config = F.wandb_config(F.FpoRunnerCfg())
  assert all(not isinstance(v, (dict, list, tuple)) for v in config.values()) and config["modes"] == "0.3/0.2/0.5"
  assert F.FpoRunnerCfg().wandb_project == "fpo_plus"
