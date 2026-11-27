"""Summarise a ``wm_grad_check.py`` output directory: does moving the actions along the
world model's gradient improve the simulator's objective, per contact class and horizon?

Writes ``summary.csv`` (long format, every group / horizon / direction / step size),
``views.json`` (the other views: directional derivatives, terms, oracle, optimisation,
WM errors; read by ``wm_grad_figures.py``) and ``report.md`` (the main views) into the
directory, and prints the report.

A sequence improved (worsened) when its simulated objective beats (falls below) the mean
of the policy's own replayed actions by more than twice the replicas' standard deviation
(floored at ``--noise-floor``). Only windows that start on track (the clip has not failed
yet) and whose sequences replayed without a reset count, unless ``--all-windows``.

  python tools/hoi/wm_grad_report.py DIR [--all-windows]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PAIRS = (
  ("wm/total/all", "total", "random0/all"),
  ("wm/object/arms", "object", "random/arms"),
  ("wm/object/legs", "object", "random/legs"),
  ("wm/body/legs", "body", "random/legs"),
  ("wm/body/arms", "body", "random/arms"),
)
"""(WM direction, objective it is scored on, random direction of the same joints)."""


def load(out: Path) -> dict:
  cfg = json.loads((out / "config.json").read_text())
  with (out / "windows.csv").open() as f:
    windows = list(csv.DictReader(f))
  data = {"cfg": cfg, "checks": json.loads((out / "checks.json").read_text()), "windows": windows}
  data["base"] = dict(np.load(out / "baseline.npz"))
  for h in cfg["horizons"]:
    data[f"h{h}"] = dict(np.load(out / f"h{h}.npz"))
    for kind in ("oracle", "opt"):
      p = out / f"{kind}_h{h}.npz"
      if p.exists():
        data[f"{kind}_h{h}"] = dict(np.load(p))
  return data


def weights(cfg) -> dict[str, np.ndarray]:
  terms = cfg["terms"]
  return {k: np.array([float(t in v) for t in terms]) for k, v in cfg["objectives"].items()}


def groups(windows: list[dict], h: int, keep: np.ndarray) -> dict[str, np.ndarray]:
  """Window masks per group at horizon ``h``."""
  cls = np.array([w[f"class_h{h}"] for w in windows])
  typ = np.array([w["type"] for w in windows])
  gait = np.array([w[f"gait_h{h}"] for w in windows])
  hands = np.array([w[f"hands_h{h}"] for w in windows])
  hchg = np.array([w[f"hand_change_h{h}"] == "True" for w in windows])
  fchg = np.array([w[f"foot_change_h{h}"] == "True" for w in windows])
  split = np.array([w["split"] for w in windows])
  out = {"all": keep}
  for c in sorted(set(cls)):
    m = keep & (cls == c)
    out[c] = m
    if c != "free":
      for t in sorted(set(typ[m])):
        out[f"{c}/{t}"] = m & (typ == t)
  for g in sorted(set(gait)):
    out[f"free/{g}"] = keep & (cls == "free") & (gait == g)
  ho = keep & (cls == "hand_object")
  out["hand_object/both_hands"] = ho & (hands == "both")
  out["hand_object/one_hand"] = ho & np.isin(hands, ["left", "right"])
  out["hand_object/contact_changes"] = ho & hchg
  out["hand_object/contact_held"] = ho & ~hchg
  fo = keep & (cls == "foot_object")
  out["foot_object/contact_changes"] = fo & fchg
  out["foot_object/contact_held"] = fo & ~fchg
  for s in sorted(set(split)):
    out[f"split/{s}"] = keep & (split == s)
  return {k: v for k, v in out.items() if v.any()}


def pct(x: np.ndarray) -> float:
  return float(100.0 * x.mean()) if x.size else float("nan")


def med(x: np.ndarray) -> float:
  x = x[np.isfinite(x)]
  return float(np.median(x)) if x.size else float("nan")


def analyse(data: dict, noise_floor: float, all_windows: bool) -> tuple[list[dict], dict]:
  cfg, base, windows = data["cfg"], data["base"], data["windows"]
  W = weights(cfg)
  layout = cfg["layout"]
  wm_dirs = [f"wm/{o}/{m}" for o, m in cfg["wm_directions"]]
  on_track = np.array([w["on_track"] == "True" for w in windows])
  keep0 = np.ones(len(windows), bool) if all_windows else on_track
  rows, views = [], defaultdict(dict)
  J_rep, rep_valid = base["J_rep"], base["rep_valid"]
  for h in cfg["horizons"]:
    d = data[f"h{h}"]
    rep = {k: np.einsum("nrk,k->nr", J_rep[:, :, h - 1], w) for k, w in W.items()}
    rv = rep_valid
    mu = {k: np.nanmean(np.where(rv, v, np.nan), 1) for k, v in rep.items()}
    sd = {k: np.nanstd(np.where(rv, v, np.nan), 1, ddof=1) for k, v in rep.items()}
    thr = {k: 2.0 * np.maximum(np.nan_to_num(v, nan=np.inf), noise_floor) for k, v in sd.items()}
    J_sim, J_wm, valid, changed = d["J_sim"], d["J_wm"], d["valid"], d["changed"]
    J_wm0 = d["J_wm0"]
    keep = keep0 & (rv.sum(1) >= 2)
    grp = groups(windows, h, keep)
    col = {(name, a, s): i for i, (name, a, s) in enumerate(layout)}
    for wm_name, obj, rnd_name in PAIRS:
      w = W[obj]
      for a in cfg["alphas"]:
        i_wm, i_rnd = col[(wm_name, a, 1)], col[(rnd_name, a, 1)]
        dsim = J_sim[:, i_wm] @ w - mu[obj]
        dwm = J_wm[:, i_wm] @ w - J_wm0 @ w
        drnd = J_sim[:, i_rnd] @ w - mu[obj]
        ok, okr = valid[:, i_wm], valid[:, i_rnd]
        for g, m in grp.items():
          mm, mr = m & ok, m & okr
          rows.append({
            "H": h, "group": g, "direction": wm_name, "objective": obj, "alpha": a, "windows": int(mm.sum()),
            "improve_pct": pct(dsim[mm] > thr[obj][mm]), "worse_pct": pct(dsim[mm] < -thr[obj][mm]),
            "random_improve_pct": pct(drnd[mr] > thr[obj][mr]), "random_worse_pct": pct(drnd[mr] < -thr[obj][mr]),
            "dJ_sim_median": med(dsim[mm]), "dJ_wm_median": med(dwm[mm]), "dJ_random_median": med(drnd[mr]),
            "realised_over_predicted_median": med(dsim[mm] / np.where(np.abs(dwm[mm]) > 0, dwm[mm], np.nan)),
            "contact_changed_pct": pct(changed[mm, i_wm] != 0), "noise_sd_median": med(sd[obj][mm]),
          })  # fmt: skip
      # Directional derivative along the WM direction: simulator central difference vs WM.
      fa = cfg["args"]["fd_alpha"]
      ip, im = col[(wm_name, fa, 1)], col[(wm_name, fa, -1)]
      dj = J_sim[:, ip] @ w - J_sim[:, im] @ w
      D_sim = dj / (2 * fa)
      oi = list(cfg["objectives"]).index(obj)
      D_wm = d["D_wm"][:, wm_dirs.index(wm_name), oi]
      sig = np.abs(dj) > np.sqrt(2) * thr[obj]
      ok = valid[:, ip] & valid[:, im]
      # Term by term: does each reward term move the same way in both along this direction?
      terms = cfg["terms"]
      sd_t = np.nanstd(np.where(rv[..., None], J_rep[:, :, h - 1], np.nan), 1, ddof=1)  # (n, terms)
      ds_t = J_sim[:, ip] - J_sim[:, im]
      dw_t = J_wm[:, ip] - J_wm[:, im]
      for ti, term in enumerate(terms):
        if term == "action_rate":
          continue
        sig_t = np.abs(ds_t[:, ti]) > 2 * np.sqrt(2) * np.maximum(np.nan_to_num(sd_t[:, ti], nan=np.inf), noise_floor)
        for g, m in grp.items():
          mm = m & ok & sig_t
          views["terms"][(h, g, wm_name, term)] = {
            "windows": int((m & ok).sum()), "significant": int(mm.sum()),
            "sign_agree_pct": pct(np.sign(ds_t[mm, ti]) == np.sign(dw_t[mm, ti])),
            "ratio_median": med(ds_t[mm, ti] / np.where(dw_t[mm, ti] != 0, dw_t[mm, ti], np.nan)),
          }  # fmt: skip
      for g, m in grp.items():
        mm = m & ok
        views["fd"][(h, g, wm_name)] = {
          "windows": int(mm.sum()), "sign_agree_pct": pct(np.sign(D_sim[mm]) == np.sign(D_wm[mm])),
          "significant_pct": pct(sig[mm]),
          "sign_agree_significant_pct": pct(np.sign(D_sim[mm & sig]) == np.sign(D_wm[mm & sig])),
          "ratio_median": med(D_sim[mm] / D_wm[mm]),
        }  # fmt: skip
    # WM prediction error of the policy's own actions after h steps.
    err = base["wm_err"][:, h - 1]
    for g, m in grp.items():
      views["wm_err"][(h, g)] = {"root_m": med(err[m, 0]), "object_m": med(err[m, 1]), "joint_rad": med(err[m, 2])}
    # Oracle: correlation of the simulator's and the WM's directional derivatives.
    if f"oracle_h{h}" in data:
      o = data[f"oracle_h{h}"]
      sigma, wi = float(o["sigma"]), o["window"]
      nd = o["gu"].shape[1]
      for obj in ("total", "object", "body"):
        w, oi = W[obj], list(cfg["objectives"]).index(obj)
        ds = (o["J_plus"][:, :nd] @ w - o["J_minus"][:, :nd] @ w) / (2 * sigma)
        dw = o["gu"][..., oi]
        ok = o["valid"][:, :nd]
        noise_var = (sd[obj][wi] ** 2) / (2 * sigma**2)  # var of a central difference from sim noise
        cos, cos_c, ratio = [], [], []
        for i in range(len(wi)):
          a, b = ds[i, ok[i]], dw[i, ok[i]]
          if len(a) < 4 or b.std() == 0:
            cos.append(np.nan)
            cos_c.append(np.nan)
            ratio.append(np.nan)
            continue
          cv = np.mean((a - a.mean()) * (b - b.mean()))
          cos.append(cv / (a.std() * b.std() + 1e-30))
          sig_var = a.var() - noise_var[i]
          cos_c.append(cv / (np.sqrt(sig_var) * b.std()) if sig_var > 0 else np.nan)
          ratio.append(np.sqrt(max(np.mean(a**2) - noise_var[i], 0.0)) / np.sqrt(np.mean(b**2)))
        cos, cos_c, ratio = np.array(cos), np.array(cos_c), np.array(ratio)
        sub = {g: m[wi] for g, m in grp.items()}
        for g, m in sub.items():
          views["oracle"][(h, g, obj)] = {
            "windows": int(m.sum()), "cos_median": med(cos[m]), "cos_noise_corrected_median": med(cos_c[m]),
            "sim_over_wm_grad_norm_median": med(ratio[m]),
          }  # fmt: skip
    if f"opt_h{h}" in data:
      o = data[f"opt_h{h}"]
      w = W["total"]
      js, jw, ok = o["J_sim"] @ w, o["J_wm"] @ w, o["valid"]
      for g, m in grp.items():
        curve = []
        for i in range(js.shape[1]):
          mm = m & ok[:, i]
          dsim = js[mm, i] - mu["total"][mm]
          curve.append({
            "dJ_sim_median": med(dsim), "dJ_wm_median": med(jw[mm, i + 1] - jw[mm, 0]),
            "improve_pct": pct(dsim > thr["total"][mm]), "worse_pct": pct(dsim < -thr["total"][mm]),
          })  # fmt: skip
        views["opt"][(h, g)] = curve
  return rows, views


def fmt(x, digits=0) -> str:
  if x is None or (isinstance(x, float) and not np.isfinite(x)):
    return "-"
  return f"{x:.{digits}f}"


def report(data, rows, views, all_windows: bool) -> str:
  cfg, checks = data["cfg"], data["checks"]
  hs = cfg["horizons"]
  fa = cfg["args"]["fd_alpha"]
  idx = {(r["H"], r["group"], r["direction"], r["alpha"]): r for r in rows}
  lines = [f"# World-model gradient check: {Path(cfg['args']['out']).name}", ""]
  lines += [f"Checkpoint `{cfg['args']['ckpt']}`, library `{cfg['args']['lib']}`, physics {cfg['physics']}, "
            f"gamma {cfg['gamma']}, survival masking {cfg['survival_masking']}. {checks['windows']} windows "
            f"({'all' if all_windows else 'on-track only'} below). Step sizes alpha are per-element RMS in raw action units.", ""]  # fmt: skip
  lines += ["## Checks", "", "```", json.dumps({k: v for k, v in checks.items() if k != "cells"}, indent=1), "```", ""]

  def grid(title, direction, alpha, group_names, note=""):
    out = [f"## {title}", "", note, "", "| group | " + " | ".join(f"H={h}" for h in hs) + " |",
           "|---|" + "---|" * len(hs)]  # fmt: skip
    for g in group_names:
      cells = []
      for h in hs:
        r = idx.get((h, g, direction, alpha))
        cells.append("-" if r is None or r["windows"] == 0 else
                     f"{fmt(r['improve_pct'])}% / {fmt(r['worse_pct'])}% (rnd {fmt(r['random_improve_pct'])}%) n={r['windows']}")  # fmt: skip
      out.append(f"| {g} | " + " | ".join(cells) + " |")
    return out + [""]

  gnames = sorted({r["group"] for r in rows})
  top = [g for g in ("all", "free", "hand_object", "foot_object", "hand_foot_object", "body_object") if g in gnames]
  note = ("Each cell: windows improved / worsened beyond 2 noise SD when the actions move along the WM gradient "
          "(random direction of the same joints and size improved), n windows.")
  for a in cfg["alphas"]:
    lines += grid(f"Total objective, all joints, alpha {a}", "wm/total/all", a, top, note)
  ho = [g for g in gnames if g.startswith("hand_object/")]
  fo = [g for g in gnames if g.startswith("foot_object/")]
  fr = [g for g in gnames if g.startswith("free/")]
  hf = [g for g in ("hand_foot_object",) if g in gnames]
  lines += grid(f"Hand on the object: object terms, arm joints, alpha {fa}", "wm/object/arms", fa, ["hand_object", *ho, *hf], note)
  lines += grid(f"Foot on the object: object terms, leg joints, alpha {fa}", "wm/object/legs", fa, ["foot_object", *fo, *hf], note)
  lines += grid(f"Feet on the floor, nothing on the object: body tracking, leg joints, alpha {fa}", "wm/body/legs", fa, ["free", *fr], note)
  lines += grid(f"Control, arms in free space: body tracking, arm joints, alpha {fa}", "wm/body/arms", fa, ["free", *fr], note)

  lines += [f"## Directional derivative along the WM direction (simulator central difference at alpha {fa})", "",
            "Each cell: sign agrees with the WM's % (among differences above noise: %), median sim/WM ratio.", "",
            "| group | direction | " + " | ".join(f"H={h}" for h in hs) + " |", "|---|---|" + "---|" * len(hs)]  # fmt: skip
  for g in top + ho[:0]:
    for wm_name, _, _ in PAIRS:
      cells = []
      for h in hs:
        v = views["fd"].get((h, g, wm_name))
        cells.append("-" if not v or v["windows"] == 0 else
                     f"{fmt(v['sign_agree_pct'])}% ({fmt(v['sign_agree_significant_pct'])}%), x{fmt(v['ratio_median'], 2)}")  # fmt: skip
      lines.append(f"| {g} | {wm_name} | " + " | ".join(cells) + " |")
  lines.append("")

  if views["terms"]:
    lines += [f"## Term by term along the WM direction (central difference at alpha {fa})", "",
              "Each cell: % of the differences above noise whose sign matches the WM's, median sim/WM ratio, "
              "(windows with a difference above noise).", ""]  # fmt: skip
    term_groups = [g for g in (*top, "hand_object/contact_held", "hand_object/contact_changes",
                               "foot_object/contact_held", "foot_object/contact_changes") if g in gnames]  # fmt: skip
    for wm_name in ("wm/total/all", "wm/object/arms", "wm/object/legs"):
      for h in hs:
        lines += [f"**{wm_name}, H={h}**", "", "| term | " + " | ".join(term_groups) + " |",
                  "|---|" + "---|" * len(term_groups)]  # fmt: skip
        for term in cfg["terms"]:
          if term == "action_rate":
            continue
          cells = []
          for g in term_groups:
            v = views["terms"].get((h, g, wm_name, term))
            cells.append("-" if not v or not v["significant"] else
                         f"{fmt(v['sign_agree_pct'])}%, x{fmt(v['ratio_median'], 2)} ({v['significant']})")  # fmt: skip
          lines.append(f"| {term} | " + " | ".join(cells) + " |")
        lines.append("")

  if views["oracle"]:
    ohs = sorted({k[0] for k in views["oracle"]})
    lines += ["## Cosine between the WM gradient and the simulator's smoothed gradient (Gaussian probes)", "",
              "Each cell: median cosine (noise-corrected), median |g_sim| / |g_WM|.", "",
              "| group | objective | " + " | ".join(f"H={h}" for h in ohs) + " |", "|---|---|" + "---|" * len(ohs)]  # fmt: skip
    for g in top:
      for obj in ("total", "object", "body"):
        cells = []
        for h in ohs:
          v = views["oracle"].get((h, g, obj))
          cells.append("-" if not v or v["windows"] == 0 else
                       f"{fmt(v['cos_median'], 2)} ({fmt(v['cos_noise_corrected_median'], 2)}), x{fmt(v['sim_over_wm_grad_norm_median'], 2)} n={v['windows']}")  # fmt: skip
        lines.append(f"| {g} | {obj} | " + " | ".join(cells) + " |")
    lines.append("")

  if views["opt"]:
    lines += ["## Gradient ascent in the WM, every iterate replayed in the simulator (total objective)", "",
              "Each cell: median simulated change / median WM-predicted change, improved %.", ""]  # fmt: skip
    for (h, g), curve in sorted(views["opt"].items()):
      if g not in top:
        continue
      lines.append(f"- H={h} {g}: " + "; ".join(
        f"{i + 1}: {fmt(c['dJ_sim_median'], 4)} / {fmt(c['dJ_wm_median'], 4)} ({fmt(c['improve_pct'])}%)" for i, c in enumerate(curve)))  # fmt: skip
    lines.append("")

  lines += ["## WM prediction error of the policy's own actions (median after H steps)", "",
            "| group | " + " | ".join(f"H={h}" for h in hs) + " |", "|---|" + "---|" * len(hs)]  # fmt: skip
  for g in top + ho + fo:
    cells = []
    for h in hs:
      v = views["wm_err"].get((h, g))
      cells.append("-" if not v else f"root {fmt(100 * v['root_m'], 1)} cm, obj {fmt(100 * v['object_m'], 1)} cm, joint {fmt(v['joint_rad'], 3)}")
    lines.append(f"| {g} | " + " | ".join(cells) + " |")
  return "\n".join(lines) + "\n"


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("out")
  ap.add_argument("--all-windows", action="store_true", help="also count windows that start after the clip failed")
  ap.add_argument("--noise-floor", type=float, default=1e-6, help="smallest noise SD of an objective")
  args = ap.parse_args()
  out = Path(args.out)
  data = load(out)
  rows, views = analyse(data, args.noise_floor, args.all_windows)
  with (out / "summary.csv").open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
  # The views behind the report, for plots: {view: [{"key": [H, group, ...], "value": ...}]}.
  (out / "views.json").write_text(
    json.dumps({name: [{"key": list(k), "value": v} for k, v in d.items()] for name, d in views.items()})
  )
  text = report(data, rows, views, args.all_windows)
  (out / "report.md").write_text(text, encoding="utf-8")
  print(text)


if __name__ == "__main__":
  main()
