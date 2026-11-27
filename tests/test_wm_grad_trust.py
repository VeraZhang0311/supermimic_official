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
