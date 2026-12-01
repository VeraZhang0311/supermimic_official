"""Per-mode episode outcomes of the student's training rollouts (supermimic.student.episodes)."""

from __future__ import annotations

import pytest
import torch

from supermimic.student.episodes import REASONS, EpisodeOutcomes

MODES = ("dense", "vr3pt", "planner")
TERMS = ("time_out", "motion_end", "anchor_pos", "anchor_ori", "bad_object", "nonfinite_state")
TIME_OUTS = ("time_out", "motion_end")


def step(outcomes, mode, frames, fired):
  """``fired``: per world, the termination terms that fired at this step."""
  n = len(mode)
  terms = {name: torch.tensor([name in f for f in fired]) for name in TERMS}
  failed = torch.tensor([any(t not in TIME_OUTS for t in f) for f in fired])
  done = torch.tensor([bool(f) for f in fired])
  return outcomes.observe(torch.tensor(mode), torch.tensor(frames), done, failed, terms)[:n]


def test_each_end_gets_one_cause_and_a_failure_wins_over_an_end():
  out = EpisodeOutcomes(MODES, dt=0.02)
  cause = step(
    out,
    mode=[0, 0, 0, 1, 1, 2, 2],
    frames=[10, 20, 30, 40, 50, 60, 70],
    fired=[
      (),  # goes on
      ("motion_end",),
      ("anchor_pos", "motion_end"),  # a fall at the clip end is a fall
      ("bad_object", "anchor_ori"),  # fall before tracking
      ("nonfinite_state", "bad_object"),  # bounds first
      ("time_out",),
      ("bad_object",),
    ],
  )
  name = [REASONS[c] if c >= 0 else None for c in cause.tolist()]
  assert name == [None, "reference_end", "fall", "fall", "bounds", "time_limit", "tracking"]


def test_window_rates_and_durations():
  out = EpisodeOutcomes(MODES, dt=0.02, window=2)
  step(out, [0, 0, 0, 2], [50, 100, 150, 25], [("motion_end",), ("anchor_pos",), ("bad_object",), ("time_out",)])
  out.end_iteration()
  m = out.metrics()
  assert m["mode/dense/episodes"] == 3 and m["mode/dense/success_rate"] == pytest.approx(1 / 3)
  assert m["mode/dense/mean_episode_s"] == pytest.approx((50 + 100 + 150) * 0.02 / 3)
  assert m["mode/dense/mean_failed_episode_s"] == pytest.approx((100 + 150) * 0.02 / 2)
  assert m["fail_dense/fall"] == pytest.approx(1 / 3) and m["fail_dense/tracking"] == pytest.approx(1 / 3)
  assert m["fail_dense/missing_hands"] == 0 and m["fail_dense/env_termination"] == 0
  assert m["mode/vr3pt/episodes"] == 0 and "mode/vr3pt/success_rate" not in m
  assert m["mode/planner/success_rate"] == 1.0 and "mode/planner/mean_failed_episode_s" not in m
  # Two more iterations: the first one leaves the window.
  step(out, [1], [10], [("anchor_ori",)])
  out.end_iteration()
  out.end_iteration()
  m = out.metrics()
  assert m["mode/dense/episodes"] == 0 and m["mode/vr3pt/episodes"] == 1 and m["fail_vr3pt/fall"] == 1.0


def test_state_round_trip():
  out = EpisodeOutcomes(MODES, dt=0.02, window=3)
  step(out, [2, 1], [7, 9], [("bad_object",), ("motion_end",)])
  out.end_iteration()
  again = EpisodeOutcomes(MODES, dt=0.02, window=3)
  again.load_state_dict(out.state_dict())
  assert again.metrics() == out.metrics() and again.iterations == 1
  with pytest.raises(ValueError):
    EpisodeOutcomes(MODES, dt=0.02, window=4).load_state_dict(out.state_dict())
