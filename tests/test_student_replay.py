"""DAgger replay ring and mode-stratified batches (supermimic.student.replay)."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from supermimic.student.model import MODE
from supermimic.student.replay import DaggerReplay, stratified_draw


def rollout(n: int, start: int, modes: torch.Tensor | None = None) -> TensorDict:
  modes = torch.arange(n) % 3 if modes is None else modes
  return TensorDict({MODE: modes, "x": torch.arange(start, start + n).float()[:, None]}, batch_size=[n])


def test_stratified_quotas_follow_the_probabilities():
  gen = torch.Generator().manual_seed(0)
  modes = torch.tensor([0] * 10 + [1] * 50 + [2] * 3)
  ids = stratified_draw(modes, 100, torch.tensor([0.3, 0.3, 0.4]), gen)
  counts = torch.bincount(modes[ids], minlength=3)
  assert counts.tolist() == [30, 30, 40]
  # A missing mode gives its share to the others.
  ids = stratified_draw(torch.tensor([0, 0, 2, 2]), 7, torch.tensor([0.3, 0.3, 0.4]), gen)
  assert set(torch.tensor([0, 0, 2, 2])[ids].tolist()) <= {0, 2} and len(ids) == 7


def test_first_batch_is_new_then_half_and_half():
  replay = DaggerReplay(capacity=50, probabilities=(0.3, 0.3, 0.4), device="cpu")
  first = rollout(30, 0)
  batch = replay.training_batch(first, 20)
  assert len(batch) == 20 and bool((batch["x"] < 30).all())
  replay.append(first)
  second = rollout(30, 100)
  batch = replay.training_batch(second, 20)
  assert int((batch["x"] >= 100).sum()) == 10 and int((batch["x"] < 30).sum()) == 10


def test_ring_overwrites_the_oldest():
  replay = DaggerReplay(capacity=50, probabilities=(0.3, 0.3, 0.4), device="cpu")
  replay.append(rollout(30, 0))
  replay.append(rollout(30, 100))
  assert replay.count == 50 and replay.cursor == 10 and replay.total_inserted == 60
  stored = set(replay.values["x"].flatten().long().tolist())
  assert stored == set(range(10, 30)) | set(range(100, 130))


def test_a_zero_probability_mode_is_never_drawn():
  gen = torch.Generator().manual_seed(0)
  modes = torch.arange(400) % 4
  ids = stratified_draw(modes, 100, torch.tensor([0.0, 0.2, 0.4, 0.4]), gen)
  assert torch.bincount(modes[ids], minlength=4).tolist() == [0, 20, 40, 40]
