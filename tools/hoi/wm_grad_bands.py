"""Simulator trust of a wm_grad_check run by band of the WM gradient norm.

The table of Dang & Edelkamp (2026, Table I) for our open-loop test: windows are
grouped by the norm G of the WM gradient of the total objective (``wm/total/all``),
in units of its median over the on-track windows, and each band gets the
simulator's directional derivative along that gradient over the WM's (trust), how
often the two agree in sign, and what the band is made of. The median undoes the
run's stratified window draw: each window is weighted by its cell's size over the
windows drawn from it.

  python tools/hoi/wm_grad_bands.py RUN_DIR [--out bands.md]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

BANDS = (0, 1, 3, 5, 10, 30, np.inf)


def cell_weights(windows: list[dict], cells: dict[str, int], hmax: int) -> np.ndarray:
  """Per window, its cell's size over the windows drawn from it (select_windows' cells)."""
  keys = []
  for w in windows:
    c = w[f"class_h{hmax}"]
    keys.append(f"{c}/{w['type']}" if c != "free" else f"free/{w[f'gait_h{hmax}']}")
  drawn = Counter(keys)
  return np.array([cells[k] / drawn[k] for k in keys], float)


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
  i = np.argsort(x)
  c = np.cumsum(w[i])
  return float(x[i][np.searchsorted(c, 0.5 * c[-1])])


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("run", type=Path)
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--noise-floor", type=float, default=1e-4)
  args = ap.parse_args()
  out = args.run
  cfg = json.loads((out / "config.json").read_text())
  checks = json.loads((out / "checks.json").read_text())
  with (out / "windows.csv").open() as f:
    windows = list(csv.DictReader(f))
  base = np.load(out / "baseline.npz")
  terms, objs = cfg["terms"], cfg["objectives"]
  w_tot = np.array([float(t in objs["total"]) for t in terms])
  layout = [tuple(x) for x in cfg["layout"]]
  fa = cfg["args"]["fd_alpha"]
  ip, im = layout.index(("wm/total/all", fa, 1)), layout.index(("wm/total/all", fa, -1))
  hmax = max(cfg["horizons"])
  wts = cell_weights(windows, checks["cells"], hmax)
  on_track = np.array([w["on_track"] == "True" for w in windows])
  nj = len(cfg["joint_names"])
  lines = [f"# Simulator trust by band of the WM gradient norm: `{out.name}`", ""]
  lines += [
    "G is the norm of the WM gradient of the total objective with respect to the window's",
    "open-loop actions (no critic). Bands are G over its median across on-track windows,",
    "weighted back to the recording's own mix of cells. Trust is the simulator's central",
    f"difference at alpha {fa} along that gradient over the WM's directional derivative.",
    "",
  ]
  for h in cfg["horizons"]:
    if h < 4:
      continue
    d = np.load(out / f"h{h}.npz")
    G = d["grad_rms"][:, 0] * np.sqrt(h * nj)
    D_wm = d["D_wm"][:, 0, 0]
    dj = d["J_sim"][:, ip] @ w_tot - d["J_sim"][:, im] @ w_tot
    D_sim = dj / (2 * fa)
    J_rep = base["J_rep"][:, :, h - 1] @ w_tot
    rv = base["rep_valid"]
    sd = np.nanstd(np.where(rv, J_rep, np.nan), 1, ddof=1)
    sig = np.abs(dj) > 2 * np.sqrt(2) * np.maximum(np.nan_to_num(sd, nan=np.inf), args.noise_floor)
    ok = on_track & d["valid"][:, ip] & d["valid"][:, im] & (rv.sum(1) >= 2) & (D_wm > 0)
    med = weighted_median(G[ok], wts[ok])
    r = G / med
    trust = D_sim / D_wm
    cls = np.array([w[f"class_h{h}"] for w in windows])
    hchg = np.array([w[f"hand_change_h{h}"] == "True" for w in windows])
    fchg = np.array([w[f"foot_change_h{h}"] == "True" for w in windows])
    lines += [f"## H = {h} (median G {med:.4g}, {int(ok.sum())} windows)", ""]
    lines += [
      "| G / median | share (weighted) | windows | trust median | trust x G/med | sign agrees | "
      "significant | free | hand_object | of which contact changes | foot_object |",
      "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
      m = ok & (r >= lo) & (r < hi)
      if not m.any():
        continue
      share = wts[m].sum() / wts[ok].sum()
      ho = m & (cls == "hand_object")

      def pct(x, w=wts, m=m):
        return 100 * w[x].sum() / w[m].sum()

      lines.append(
        f"| {lo:g}–{hi:g} | {100 * share:.1f}% | {int(m.sum())} | {np.median(trust[m]):.2f} | "
        f"{np.median(trust[m] * r[m]):.2f} | {100 * np.mean(np.sign(D_sim[m]) == np.sign(D_wm[m])):.0f}% | "
        f"{100 * sig[m].mean():.0f}% | {pct(m & (cls == 'free')):.0f}% | {pct(ho):.0f}% | "
        f"{100 * hchg[ho].mean() if ho.any() else float('nan'):.0f}% | {pct(m & (cls == 'foot_object')):.0f}% |"
      )
    # Which classes carry the large norms (unweighted: per class, its windows' G / median).
    lines += ["", "| class | windows | median G / med | p90 | share above 3x | share above 10x |", "|---|---|---|---|---|---|"]
    groups = {c: ok & (cls == c) for c in sorted(set(cls[ok]))}
    groups["hand_object/contact_changes"] = ok & (cls == "hand_object") & hchg
    groups["hand_object/contact_held"] = ok & (cls == "hand_object") & ~hchg
    groups["foot_object/contact_changes"] = ok & (cls == "foot_object") & fchg
    for c, m in groups.items():
      if m.sum() < 5:
        continue
      lines.append(
        f"| {c} | {int(m.sum())} | {np.median(r[m]):.2f} | {np.quantile(r[m], 0.9):.2f} | "
        f"{100 * (r[m] > 3).mean():.1f}% | {100 * (r[m] > 10).mean():.1f}% |"
      )
    lines.append("")
  text = "\n".join(lines)
  print(text)
  if args.out:
    args.out.write_text(text)


if __name__ == "__main__":
  main()
