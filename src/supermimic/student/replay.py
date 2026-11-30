"""DAgger data aggregation: a bounded ring of labelled student observations.

Port of ProtoMotions' ``DaggerReplay`` / ``MultimodalReplay`` / ``NoObjectReplay``:
each update batch takes half its samples from the rollout just collected and half
from the ring (the very first update only the rollout); both halves are
mode-stratified with fixed quotas (with replacement inside each mode's pool),
then shuffled. The rollout is appended after the updates. Unlike ProtoMotions the
ring may live on the GPU.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from supermimic.student.model import MODE


def stratified_draw(
  modes: torch.Tensor, n: int, probabilities: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
  """``n`` indices into ``modes``: per-mode quotas from ``probabilities`` over the
  modes present (largest remainders get the leftovers), drawn with replacement
  within each mode, shuffled."""
  device = modes.device
  num_modes = probabilities.numel()
  available = torch.bincount(modes, minlength=num_modes)[:num_modes] > 0
  weights = probabilities.double().to(device) * available
  if not weights.sum() > 0:
    raise ValueError("no mode to draw from")
  quota = weights / weights.sum() * n
  counts = quota.floor().long()
  order = (quota - counts).argsort(descending=True)
  counts[order[: n - int(counts.sum())]] += 1
  out = []
  for mode, count in enumerate(counts.tolist()):
    if count:
      pool = torch.nonzero(modes == mode).flatten()
      out.append(pool[torch.randint(len(pool), (count,), generator=generator, device=device)])
  ids = torch.cat(out)
  return ids[torch.randperm(n, generator=generator, device=device)]


class DaggerReplay:
  def __init__(self, capacity: int, probabilities: tuple[float, ...], device: str, seed: int = 43):
    if capacity <= 0:
      raise ValueError("capacity must be positive")
    self.capacity, self.count, self.cursor, self.total_inserted = int(capacity), 0, 0, 0
    self.device = device
    self.probabilities = torch.tensor(probabilities, dtype=torch.float64)
    self.values: dict[str, torch.Tensor] = {}
    self.generator = torch.Generator(device=device).manual_seed(seed)

  def training_batch(self, current: TensorDict, batch_size: int) -> TensorDict:
    """Half from ``current`` (all of it before anything is stored), half from the ring."""
    if not 0 < batch_size <= len(current):
      raise ValueError("the batch must fit the current rollout")
    gen = self.generator
    new_n = batch_size if not self.count else batch_size // 2
    new = current[stratified_draw(current[MODE].to(self.device), new_n, self.probabilities, gen).to(current.device)]
    if not self.count:
      return new.to(self.device)
    old_ids = stratified_draw(self.values[MODE][: self.count], batch_size - new_n, self.probabilities, gen)
    old = TensorDict({k: v[old_ids] for k, v in self.values.items()}, batch_size=[len(old_ids)], device=self.device)
    return torch.cat([new.to(self.device), old], dim=0)

  def append(self, batch: TensorDict) -> None:
    n = len(batch)
    if n > self.capacity:
      raise ValueError("rollout larger than the replay")
    if not self.values:
      self.values = {
        k: torch.empty((self.capacity, *v.shape[1:]), dtype=v.dtype, device=self.device) for k, v in batch.items()
      }
    if set(self.values) != set(batch.keys()):
      raise ValueError("replay schema changed")
    ids = (torch.arange(n, device=self.device) + self.cursor) % self.capacity
    for k, v in batch.items():
      self.values[k][ids] = v.to(self.device)
    self.cursor = (self.cursor + n) % self.capacity
    self.count = min(self.capacity, self.count + n)
    self.total_inserted += n
