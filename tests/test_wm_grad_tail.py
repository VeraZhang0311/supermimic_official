"""Statistics of tools/hoi/wm_grad_tail.py on synthetic gradients."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import wm_grad_tail as T  # noqa: E402


def synthetic(G1, G2, dot, med=1.0):
  n = len(G1)
  return {
    "G1": np.asarray(G1, float), "G2": np.asarray(G2, float), "dot": np.asarray(dot, float),
    "med": np.full(n, med), "value": np.arange(n, dtype=float), "ret1": np.zeros(n),
    "step_norm": np.ones((n, 4)), "group": np.zeros(n, np.int64),
  }  # fmt: skip


def test_band_edges():
  r = np.array([0.0, 0.99, 1.0, 2.9, 3.0, 9.99, 10.0, 30.0, 1e6])
  assert T.band_of(r).tolist() == [0, 0, 1, 1, 2, 3, 4, 5, 5]


def test_contact_group_precedence():
  hand = np.array([False, True, True, True, False])
  change = np.array([False, False, True, True, False])
  foot = np.array([False, False, False, True, True])
  assert T.contact_group(hand, change, foot).tolist() == [0, 1, 2, 3, 3]


def test_identical_redraw_worth_equals_norm():
  rng = np.random.default_rng(0)
  G = np.exp(rng.normal(size=4000))
  d = synthetic(G, G, G**2, med=float(np.median(G)))
  p = T.pooled(d)
  assert np.allclose(p["c"], p["r"])
  caps = T.cap_table(p, len(G), reps=5, rng=rng)
  for c in caps:
    # With g' = g the worth is the norm, so a cap removes the same share of both.
    assert np.isclose(c["worth_removed"], c["norm_removed"])
    assert np.isclose(c["capped"], np.mean(p["r"] > c["k"]))


def test_orthogonal_redraw_has_no_worth():
  G = np.linspace(0.5, 5, 100)
  d = synthetic(G, G, np.zeros_like(G), med=float(np.median(G)))
  bands = T.band_table(T.pooled(d), len(G), reps=5, rng=np.random.default_rng(0))
  for b in bands:
    if b["rollouts"]:
      assert b["worth"] == 0.0


def test_cap_removes_only_above_k():
  G = np.array([1.0, 1.0, 1.0, 20.0])
  d = synthetic(G, G, G**2, med=1.0)
  caps = {c["k"]: c for c in T.cap_table(T.pooled(d), 4, reps=5, rng=np.random.default_rng(0))}
  # Cap 10 shortens the 20 to 10: removes 10 of the summed 23.
  assert np.isclose(caps[10]["norm_removed"], 10 / 23)
  assert np.isclose(caps[30]["norm_removed"], 0.0)
  assert np.isclose(caps[1]["norm_removed"], 19 / 23)
