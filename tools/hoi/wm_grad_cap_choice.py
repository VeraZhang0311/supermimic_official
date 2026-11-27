"""What a per-rollout cap at k x median keeps of the gradient the simulator confirms.

Combines two runs at the same checkpoint and horizon:

- ``wm_grad_tail.py``: the distribution of r = G / batch median over training starts.
- ``wm_grad_trust.py``: the simulator's trust by band of r. Trust is the sum ratio of
  the simulator's change to the WM's predicted change, at one perturbation size.

A rollout of norm r is taken to be worth ``t(band(r)) * r``: the part of it the
simulator confirms. Capping it at k scales it, and so its worth, by ``min(1, k / r)``.
For every k this reports:

- the share of the summed norm the cap removes;
- the share of the summed confirmed worth it removes;
- precision: the share of the capped update that the simulator confirms.

Bootstrap intervals resample the trust windows within each band. Also reported: trust
by reference contact class and band.

  python tools/hoi/wm_grad_cap_choice.py TAIL_DIR TRUST_DIR [--h 32] [--delta 0.05] [--out cap_choice.md]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

BANDS = (0.0, 1.0, 3.0, 5.0, 10.0, 30.0, np.inf)
CAPS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)


def band_of(r: np.ndarray) -> np.ndarray:
  return np.searchsorted(np.asarray(BANDS[1:-1]), r, side="right")


def cap_metrics(r: np.ndarray, t_band: np.ndarray) -> list[dict]:
  """Per cap: norm removed, worth removed, precision, for training rollouts ``r`` whose
  band trust is ``t_band`` (one value per band)."""
  t = t_band[band_of(r)]
  worth = t * r
  out = []
  for k in CAPS:
    w = np.minimum(1.0, k / r)
    out.append({
      "k": k, "capped": float((r > k).mean()), "norm_removed": float(1 - (w * r).sum() / r.sum()),
      "worth_removed": float(1 - (w * worth).sum() / worth.sum()), "precision": float((w * worth).sum() / (w * r).sum()),
    })  # fmt: skip
  return out


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("tail", type=Path)
  ap.add_argument("trust", type=Path)
  ap.add_argument("--h", type=int, default=32)
  ap.add_argument("--delta", type=float, default=0.05)
  ap.add_argument("--reps", type=int, default=500)
  ap.add_argument("--out", type=Path, default=None)
  args = ap.parse_args()
  rng = np.random.default_rng(0)
  tail = np.load(args.tail / f"tail_h{args.h}.npz")
  r_train = np.concatenate([tail["G1"], tail["G2"]]) / np.concatenate([tail["med"], tail["med"]])
  tr = np.load(args.trust / f"trust_h{args.h}.npz")
  cfg = json.loads((args.trust / "config.json").read_text())
  di = cfg["deltas"].index(args.delta)
  with (Path(cfg["windows"]) / "windows.csv").open() as f:
    windows = list(csv.DictReader(f))
  wi = tr["window"]
  on = np.array([w["on_track"] == "True" for w in windows])[wi]
  ok = on & tr["valid0"].all(1) & tr["valid"][:, di].all(1) & (tr["G"] > 0)
  r = tr["G"] / cfg["train_median"]
  pred = 2 * tr["eps"][:, di] * tr["G"]
  ds = tr["J_sim"][:, di, 0] - tr["J_sim"][:, di, 1]
  b = band_of(r)
  nb = len(BANDS) - 1
  sel = [np.nonzero(ok & (b == i))[0] for i in range(nb)]
  t_hat = np.array([ds[s].sum() / pred[s].sum() if len(s) else 0.0 for s in sel])
  boots = []
  for _ in range(args.reps):
    tb = []
    for s in sel:
      q = rng.choice(s, len(s)) if len(s) else s
      tb.append(ds[q].sum() / pred[q].sum() if len(s) else 0.0)
    boots.append(cap_metrics(r_train, np.array(tb)))
  point = cap_metrics(r_train, t_hat)

  def ci(key, i):
    v = [bt[i][key] for bt in boots]
    return np.quantile(v, [0.025, 0.975])

  L = [f"# Cap choice from the simulator's trust (H = {args.h}, max |delta| = {args.delta})", ""]
  L += [f"Training rollouts: {len(r_train)} from `{args.tail}`. Trust windows: {int(ok.sum())} from `{args.trust}`.", ""]
  L += ["| band of G / median | trust (sum ratio) | training rollouts | share of sum G |", "|---|---|---|---|"]
  bt = band_of(r_train)
  for i, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:], strict=True)):
    m = bt == i
    L.append(f"| {lo:g}-{hi:g} | {t_hat[i]:.2f} | {100 * m.mean():.2f}% | {100 * r_train[m].sum() / r_train.sum():.1f}% |")
  L += ["", "| cap k | capped | sum G removed | confirmed worth removed [95%] | precision of the capped update [95%] |",
        "|---|---|---|---|---|"]  # fmt: skip
  for i, p in enumerate(point):
    a, c = ci("worth_removed", i), ci("precision", i)
    L.append(
      f"| {p['k']} | {100 * p['capped']:.1f}% | {100 * p['norm_removed']:.1f}% | "
      f"{100 * p['worth_removed']:.1f}% [{100 * a[0]:.1f}, {100 * a[1]:.1f}] | {p['precision']:.3f} [{c[0]:.3f}, {c[1]:.3f}] |"
    )
  # Trust by reference contact class (the recording's contacts over the window) and band.
  cls = np.array([w[f"class_h{args.h}"] for w in windows])[wi]
  hchg = np.array([w[f"hand_change_h{args.h}"] == "True" for w in windows])[wi]
  groups = {
    "free": cls == "free", "hand_object, contact held": (cls == "hand_object") & ~hchg,
    "hand_object, contact made/broken": (cls == "hand_object") & hchg, "foot_object": cls == "foot_object",
    "hand_foot_object": cls == "hand_foot_object", "body_object": cls == "body_object",
  }  # fmt: skip
  coarse = ((0, 1), (1, 3), (3, np.inf))
  L += ["", "| contact class | " + " | ".join(f"trust, G/med {lo:g}-{hi:g} (n)" for lo, hi in coarse) + " |",
        "|---|" + "---|" * len(coarse)]  # fmt: skip
  for name, g in groups.items():
    cells = []
    for lo, hi in coarse:
      m = ok & g & (r >= lo) & (r < hi)
      cells.append(f"{ds[m].sum() / pred[m].sum():.2f} ({int(m.sum())})" if m.sum() >= 10 else f"- ({int(m.sum())})")
    L.append(f"| {name} | " + " | ".join(cells) + " |")
  text = "\n".join(L)
  print(text)
  if args.out:
    args.out.write_text(text)


if __name__ == "__main__":
  main()
