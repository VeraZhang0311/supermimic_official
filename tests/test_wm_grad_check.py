"""tools/hoi/wm_grad_check.py: the pieces that do not need a simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from supermimic.utils.tracking_reward import tracking_reward

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import wm_grad_check as w  # noqa: E402


def _unit_quat(*shape: int) -> torch.Tensor:
  q = torch.randn(*shape, 4)
  return q / q.norm(dim=-1, keepdim=True)


def test_tracking_terms_sum_to_tracking_reward():
  from mjlab.utils.lab_api.math import matrix_from_quat

  torch.manual_seed(0)
  B, nb, J = 6, 5, 4
  aux = torch.cat([torch.randn(B, 3), _unit_quat(B)], -1)
  pos, rot = torch.randn(B, nb, 3), matrix_from_quat(_unit_quat(B, nb))
  lin, ang = torch.randn(B, nb, 3), torch.randn(B, nb, 3)
  joint = torch.randn(B, 2 * J)
  action, last = torch.randn(B, J), torch.randn(B, J)
  tpos, tquat = torch.randn(B, nb, 3), _unit_quat(B, nb)
  tlin, tang = torch.randn(B, nb, 3), torch.randn(B, nb, 3)
  limits = torch.stack([-0.5 * torch.ones(J), 0.5 * torch.ones(J)], -1)
  args = (aux, pos, rot, lin, ang, joint, action, last, tpos, tquat, tlin, tang, limits, 0.02)
  terms = w.tracking_terms(*args)
  assert terms.shape == (B, len(w.TRACK_TERMS))
  torch.testing.assert_close(terms.sum(-1), tracking_reward(*args))
  assert (terms[:, w.TRACK_TERMS.index("action_rate")] <= 0).all()


def test_objectives_leave_out_action_rate():
  total = w.objective_weights("total")
  assert total[w.TERMS.index("action_rate")] == 0 and total.sum() == len(w.TERMS) - 1
  assert w.objective_weights("object").sum() == len(w.HOI_TERMS)
  assert w.objective_weights("body")[w.TERMS.index("joint_limit")] == 0


def test_discount_matches_the_bptt_return():
  torch.manual_seed(1)
  B, L, K = 3, 5, 2
  terms, p = torch.randn(B, L, K), torch.rand(B, L) * 0.3
  gamma = 0.9
  ret, survival = torch.zeros(B, K), torch.ones(B)
  expected = []
  for t in range(L):  # BpttPolicyLearner._imagine
    ret = ret + gamma**t * survival[:, None] * terms[:, t]
    survival = survival * (1 - p[:, t])
    expected.append(ret)
  torch.testing.assert_close(w.discount(terms, p, gamma, True), torch.stack(expected, 1))
  plain = torch.cumsum(gamma ** torch.arange(L)[None, :, None] * terms, 1)
  torch.testing.assert_close(w.discount(terms, p, gamma, False), plain)


def test_rms_unit_restricts_and_normalises():
  torch.manual_seed(2)
  g = torch.randn(4, 3, 6) * torch.tensor([1.0, 2.0, 3.0, 4.0])[:, None, None]
  mask = torch.tensor([True, False, True, False, False, True])
  u, rms = w.rms_unit(g, mask)
  assert (u[..., ~mask] == 0).all()
  torch.testing.assert_close(u[..., mask].pow(2).mean(dim=(1, 2)), torch.ones(4))
  torch.testing.assert_close(rms, g[..., mask].pow(2).mean(dim=(1, 2)).sqrt())


def test_joint_masks_split_arms_and_legs():
  names = ["left_hip_pitch_joint", "left_knee_joint", "left_ankle_roll_joint", "waist_yaw_joint",
           "left_shoulder_pitch_joint", "left_elbow_joint", "left_wrist_yaw_joint"]  # fmt: skip
  m = w.joint_masks(names)
  assert m["legs"].tolist() == [True, True, True, False, False, False, False]
  assert m["arms"].tolist() == [False, False, False, False, True, True, True]
  assert m["all"].all()


def _flags(rows: list[str]) -> np.ndarray:
  """Rows of seven 0/1 characters in CONTACT_FLAGS order."""
  return np.array([[c == "1" for c in r] for r in rows])


def test_classify_contact_windows():
  free = w.classify(_flags(["0000011", "0000011", "0000011"]))
  assert w.CLASSES[free["class"]] == "free" and w.GAITS[free["gait"]] == "double"
  step = w.classify(_flags(["0000011", "0000010", "0000010"]))
  assert w.GAITS[step["gait"]] == "steps"
  single = w.classify(_flags(["0000010", "0000010"]))
  assert w.GAITS[single["gait"]] == "single"
  hand = w.classify(_flags(["1000111", "1100111", "0100111"]))
  assert w.CLASSES[hand["class"]] == "hand_object" and w.HANDS[hand["hands"]] == "both" and hand["hand_change"]
  held = w.classify(_flags(["0100111", "0100111"]))
  assert w.HANDS[held["hands"]] == "right" and not held["hand_change"]
  both = w.classify(_flags(["1001111", "1001101"]))
  assert w.CLASSES[both["class"]] == "hand_foot_object" and not both["foot_change"]
  foot = w.classify(_flags(["0001111", "0000111"]))
  assert w.CLASSES[foot["class"]] == "foot_object" and foot["foot_change"]
  body = w.classify(_flags(["0000111"]))
  assert w.CLASSES[body["class"]] == "body_object"
