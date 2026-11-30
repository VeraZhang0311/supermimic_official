"""SuperMimicRunner._init_from_weights: which weights a new run takes from ``init_from``."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from supermimic.runners.supermimic_runner import SuperMimicRunner


class _Dynamics(nn.Module):
  """Stands in for Dynamics: a network plus the action-contract buffers."""

  def __init__(self, scale: float = 0.5) -> None:
    super().__init__()
    self.net = nn.Linear(7, 3)
    self.register_buffer("action_scale", torch.full((3,), scale))
    self.register_buffer("action_offset", torch.zeros(3))


def _runner(seed: int, init_world_model: bool = True, scale: float = 0.5) -> SimpleNamespace:
  torch.manual_seed(seed)
  return SimpleNamespace(
    cfg=SimpleNamespace(init_world_model=init_world_model),
    device="cpu",
    policy_learner=SimpleNamespace(actor=nn.Linear(4, 3), ema_actor=nn.Linear(4, 3), critic=nn.Linear(6, 1)),
    _dynamics=_Dynamics(scale),
    _sim_context=SimpleNamespace(mean=torch.zeros(2), scale=torch.ones(2), output_dim=2),
  )


def _save(runner: SimpleNamespace, path) -> None:
  learner = runner.policy_learner
  for name, module in (("actor", learner.actor), ("actor_ema", learner.ema_actor), ("critic", learner.critic)):
    torch.save(module.state_dict(), path / f"{name}.pt")
  ctx = runner._sim_context
  torch.save({"dynamics": runner._dynamics.state_dict(), "sim_context": {"mean": ctx.mean, "scale": ctx.scale}},
             path / "world_model.pt")  # fmt: skip


def _same(a: nn.Module, b: nn.Module) -> bool:
  return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))


@pytest.mark.parametrize("init_world_model", [True, False])
def test_world_model_is_loaded_only_when_asked(tmp_path, init_world_model) -> None:
  src = _runner(0)
  _save(src, tmp_path)
  new = _runner(1, init_world_model)
  fresh = _Dynamics()
  fresh.load_state_dict(new._dynamics.state_dict())
  SuperMimicRunner._init_from_weights(new, tmp_path)
  for name in ("actor", "ema_actor", "critic"):
    assert _same(getattr(new.policy_learner, name), getattr(src.policy_learner, name))
  assert _same(new._dynamics, src._dynamics) == init_world_model
  assert _same(new._dynamics, fresh) != init_world_model


def test_fresh_world_model_still_checks_the_action_contract(tmp_path) -> None:
  _save(_runner(0, scale=0.5), tmp_path)
  with pytest.raises(ValueError, match="action_scale"):
    SuperMimicRunner._init_from_weights(_runner(1, init_world_model=False, scale=0.35), tmp_path)
