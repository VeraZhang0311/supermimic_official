"""Per-mode outcomes of the student's training episodes, counted like ProtoMotions'
multimodal DAgger dashboard (``multimodal_noobject_episodes.py``).

Every episode end gets exactly one cause, the first of these that applies:

  bounds           the robot or object state diverged (``nonfinite_state``)
  fall             the torso left the reference in height or tilt (``anchor_pos`` / ``anchor_ori``)
  tracking         the object left the reference relative to the torso (``bad_object``)
  missing_hands    Supermimic has no such termination: always 0
  failure_other    any other failure termination
  env_termination  a reset with neither a failure nor a clip / time-limit end (none in this env)
  reference_end    the clip ended (``motion_end``)
  time_limit       the episode reached the env's time limit (``time_out``)

The first six are failures, and a failure wins over a coincident end. A success is
an episode that ended without one. Rates and mean durations are over the episodes
that ended in the last ``window`` iterations (100 × 4096 worlds × 4 steps, the same
number of env steps as ProtoMotions' 100 × 1024 × 16).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

REASONS = (
  "bounds", "fall", "tracking", "missing_hands", "failure_other", "env_termination", "reference_end", "time_limit",
)  # fmt: skip
FAILURES = 6
CAUSE_TERMS = {
  "bounds": ("nonfinite_state",),
  "fall": ("anchor_pos", "anchor_ori"),
  "tracking": ("bad_object",),
  "missing_hands": (),
  "reference_end": ("motion_end",),
  "time_limit": ("time_out",),
}


class EpisodeOutcomes:
  def __init__(self, modes: Sequence[str], dt: float, window: int = 100, device: str | torch.device = "cpu"):
    if window <= 0 or dt <= 0:
      raise ValueError("window and dt must be positive")
    self.modes, self.dt, self.window = tuple(modes), float(dt), int(window)
    shape = (len(self.modes), len(REASONS))
    self.count = torch.zeros(shape, dtype=torch.long, device=device)  # the running iteration
    self.frames = torch.zeros_like(self.count)
    self.ring_count = torch.zeros((self.window, *shape), dtype=torch.long)
    self.ring_frames = torch.zeros_like(self.ring_count)
    self.iterations = 0

  def observe(
    self,
    mode: torch.Tensor,
    frames: torch.Tensor,
    done: torch.Tensor,
    failed: torch.Tensor,
    terms: Mapping[str, torch.Tensor],
  ) -> torch.Tensor:
    """One env step of every world: ``mode`` the world's mode before the reset,
    ``frames`` its episode length including this step, ``done`` whether the episode
    ended here, ``failed`` whether a failure (non-time-out) termination fired,
    ``terms`` every termination term's flag. Returns each world's cause index (-1:
    the episode goes on). No host sync."""
    done, failed = done.bool(), failed.bool()

    def any_of(cause: str) -> torch.Tensor:
      out = torch.zeros_like(done)
      for name in CAUSE_TERMS[cause]:
        if name in terms:
          out = out | terms[name].bool()
      return out

    ended = any_of("reference_end") | any_of("time_limit")
    candidates = (
      any_of("bounds"),
      failed & any_of("fall"),
      failed & any_of("tracking"),
      failed & any_of("missing_hands"),
      failed,
      ~ended,
      any_of("reference_end"),
      any_of("time_limit"),
    )
    cause = torch.full_like(mode, -1, dtype=torch.long)
    remaining = done.clone()
    for index, candidate in enumerate(candidates):
      selected = remaining & candidate
      cause = torch.where(selected, torch.full_like(cause, index), cause)
      remaining &= ~selected
    ids = mode.long() * len(REASONS) + cause.clamp(min=0)
    self.count.view(-1).index_add_(0, ids, done.long())
    self.frames.view(-1).index_add_(0, ids, frames.long() * done.long())
    return cause

  def end_iteration(self) -> None:
    """Close the running iteration into the window (one host sync)."""
    slot = self.iterations % self.window
    self.ring_count[slot].copy_(self.count.cpu())
    self.ring_frames[slot].copy_(self.frames.cpu())
    self.count.zero_()
    self.frames.zero_()
    self.iterations += 1

  def metrics(self) -> dict[str, float]:
    """``mode/<mode>/{episodes, success_rate, mean_episode_s, mean_failed_episode_s}``
    and ``fail_<mode>/<cause>`` (share of the mode's episodes) over the window."""
    count, frames = self.ring_count.sum(0), self.ring_frames.sum(0)
    out: dict[str, float] = {}
    for m, name in enumerate(self.modes):
      n = int(count[m].sum())
      failures = int(count[m, :FAILURES].sum())
      out[f"mode/{name}/episodes"] = n
      if n:
        out[f"mode/{name}/success_rate"] = 1.0 - failures / n
        out[f"mode/{name}/mean_episode_s"] = int(frames[m].sum()) * self.dt / n
        for r, reason in enumerate(REASONS[:FAILURES]):
          out[f"fail_{name}/{reason}"] = int(count[m, r]) / n
      if failures:
        out[f"mode/{name}/mean_failed_episode_s"] = int(frames[m, :FAILURES].sum()) * self.dt / failures
    return out

  def state_dict(self) -> dict:
    return {
      "modes": self.modes, "reasons": REASONS, "window": self.window, "iterations": self.iterations,
      "ring_count": self.ring_count.clone(), "ring_frames": self.ring_frames.clone(),
    }  # fmt: skip

  def load_state_dict(self, state: dict) -> None:
    if tuple(state["modes"]) != self.modes or tuple(state["reasons"]) != REASONS or state["window"] != self.window:
      raise ValueError("episode outcome schema changed")
    self.ring_count.copy_(state["ring_count"])
    self.ring_frames.copy_(state["ring_frames"])
    self.iterations = int(state["iterations"])
    self.count.zero_()
    self.frames.zero_()
