"""Pure helpers of tools/hoi/wm_grad_trust.py."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import wm_grad_trust as T  # noqa: E402


def test_scale_delta_max_element_and_predicted_change():
  g = torch.randn(5, 8, 3)
  d, eps = T.scale_delta(g, 0.05)
  assert torch.allclose(d.flatten(1).abs().amax(1), torch.full((5,), 0.05))
  G = g.flatten(1).norm(dim=1)
  # A linear objective with gradient g changes by 2 g.d between +d and -d, which is 2 eps G.
  assert torch.allclose(2 * (g * d).sum((1, 2)), 2 * eps * G, rtol=1e-5)
  # The direction is the gradient's.
  assert torch.allclose(d / d.flatten(1).norm(dim=1)[:, None, None], g / G[:, None, None], atol=1e-6)


def test_clamp_frames_holds_the_last_frame_of_a_clip():
  ends = torch.tensor([10, 25, 40])
  m0 = torch.tensor([0, 8, 12, 39])
  assert T.clamp_frames(ends, m0, 0).tolist() == [0, 8, 12, 39]
  assert T.clamp_frames(ends, m0, 5).tolist() == [5, 9, 17, 39]
  assert T.clamp_frames(ends, m0, 20).tolist() == [9, 9, 24, 39]


def test_leading_steps_perturbs_only_the_first_steps():
  g = torch.randn(4, 6, 3)
  assert torch.equal(T.leading_steps(g, 0), g)
  gp = T.leading_steps(g, 1)
  assert torch.equal(gp[:, 0], g[:, 0])
  assert not gp[:, 1:].any()
  d, eps = T.scale_delta(gp, 0.05)
  assert not d[:, 1:].any()
  assert torch.allclose(d[:, 0].abs().amax(-1), torch.full((4,), 0.05))
  # The full gradient's change along a step-0 delta is the step-0 part's: 2 eps |g_0|.
  assert torch.allclose(2 * (g * d).sum((1, 2)), 2 * eps * g[:, 0].norm(dim=-1), rtol=1e-5)
