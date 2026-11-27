"""Slide figures of a ``wm_grad_check.py`` run, from the files ``wm_grad_report.py`` writes
(``summary.csv``, ``views.json``) and ``config.json``.

  python tools/hoi/wm_grad_figures.py DIR OUT_DIR [--font FONT_FILE]

Writes one PNG per figure into OUT_DIR (light theme, 16:9-friendly, 200 dpi):

  fig0_method          what the test does
  fig1_improvement     share of windows a WM-gradient step improves, per contact situation, against
                       a random direction of the same joints
  fig2_sign_by_contact does the simulator move the way the WM says (sign of the directional derivative)
                       against the horizon, per contact situation
  fig3_magnitude       simulator / WM size of that derivative against the horizon
  fig4_ascent          gradient ascent in the WM, every iterate replayed in the simulator
  fig5_step_size       improved / worsened against the horizon, per step size
  fig6_by_object       hand and foot on the object, per object type
  fig7_terms           sign agreement term by term while a hand is on the object
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
RANDOM = "#b9b7ae"  # the random-direction baseline: a neutral reference, not a category
ALPHA_RAMP = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")  # ordinal blue, light -> dark (validated)
OBJECTS = ("largebox", "smallbox", "plasticbox", "suitcase", "whitechair", "woodchair", "largetable", "smalltable")
OBJECT_NAMES = {
  "largebox": "large box", "smallbox": "small box", "plasticbox": "plastic box", "suitcase": "suitcase",
  "whitechair": "white chair", "woodchair": "wood chair", "largetable": "large table", "smalltable": "small table",
}  # fmt: skip
DPI = 200


def style(font: str | None, bold: str | None = None) -> None:
  global BOLD
  if bold:
    font_manager.fontManager.addfont(bold)
    BOLD = font_manager.FontProperties(fname=bold)
  if font:
    font_manager.fontManager.addfont(font)
    family = font_manager.FontProperties(fname=font).get_name()
  else:
    family = "DejaVu Sans"
  plt.rcParams.update({
    "font.family": family, "font.size": 12, "axes.titlesize": 17, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "axes.labelsize": 13, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1.0, "legend.frameon": False,
    "legend.fontsize": 12, "text.color": INK, "savefig.facecolor": SURFACE, "lines.solid_capstyle": "round",
  })  # fmt: skip


def clean(ax, grid: str = "y") -> None:
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  if grid:
    ax.grid(True, axis=grid)
    ax.set_axisbelow(True)


BOLD: font_manager.FontProperties | None = None
"""The title face (``--font-bold``); None falls back to the regular face at bold weight."""


def header(fig, title: str, sub: str | None = None, handles=None, ncols: int = 2) -> None:
  """Title and subtitle at the figure's left edge, and an optional legend row under them."""
  kw = {"fontproperties": BOLD, "fontsize": 19} if BOLD else {"fontsize": 19, "fontweight": "bold"}
  fig.text(0.012, 0.965, title, color=INK, va="top", **kw)
  if sub:
    fig.text(0.012, 0.895, sub, color=INK2, fontsize=12.5, va="top")
  if handles:
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 0.845), ncols=ncols, frameon=False,
               handlelength=1.6, fontsize=12.5, columnspacing=2.0)  # fmt: skip


def save(fig, out: Path, name: str) -> None:
  fig.savefig(out / f"{name}.png", dpi=DPI)
  plt.close(fig)
  print(out / f"{name}.png")


def load(run: Path) -> tuple[dict, dict, dict]:
  rows = {}
  with (run / "summary.csv").open() as f:
    for r in csv.DictReader(f):
      rows[(int(r["H"]), r["group"], r["direction"], float(r["alpha"]))] = r
  views = {name: {tuple(e["key"]): e["value"] for e in items}
           for name, items in json.loads((run / "views.json").read_text()).items()}  # fmt: skip
  return rows, views, json.loads((run / "config.json").read_text())


def num(row: dict, key: str) -> float:
  return float(row[key]) if row[key] not in ("", "nan") else float("nan")


def end_label(ax, x, y, text, color=INK2, dx=6) -> None:
  ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center", fontsize=12, color=color)


# ---------------------------------------------------------------------- figures


def fig_method(out: Path) -> None:
  fig, ax = plt.subplots(figsize=(13.33, 3.9))
  ax.set_axis_off()
  ax.set_xlim(0, 100)
  ax.set_ylim(0, 20)
  steps = [
    ("1  Snapshot", "policy rollout in the sim;\nfull state at step t (qpos,\nqvel, warm start, delay\nbuffer)"),
    ("2  WM gradient", "$J_H(a)=\\sum_t \\gamma^t S_t r_t$\nover the next H actions,\nno critic, open loop;\n$\\hat g=\\nabla_a J_H$"),
    ("3  Perturb", "$a' = a + \\alpha\\,\\hat g/\\mathrm{rms}(\\hat g)$\nα = 0.003 … 0.1;\nalso random directions\nof the same joints"),
    ("4  Replay in the sim", "restore the snapshot,\nplay a' open loop,\nscore with the same\nreward functions"),
    ("5  Compare", "$\\Delta J_\\mathrm{sim}$ against noise\n(4 replays of a):\nimproved if > 2 SD"),
  ]
  w, gap, y0, h = 17.6, 2.5, 0.5, 17.5
  for k, (head, body) in enumerate(steps):
    x = k * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="#f0efec", ec=AXIS, lw=1))
    hk = {"fontproperties": BOLD, "fontsize": 14.5} if BOLD else {"fontsize": 14.5, "fontweight": "bold"}
    ax.text(x + 1.1, y0 + h - 1.6, head, va="top", color=INK, **hk)
    ax.text(x + 1.1, y0 + h - 5.4, body, fontsize=11.5, va="top", color=INK2, linespacing=1.5)
    if k < len(steps) - 1:
      ax.add_patch(FancyArrowPatch((x + w + 0.3, y0 + h / 2), (x + w + gap - 0.3, y0 + h / 2),
                                   arrowstyle="-|>", mutation_scale=13, color=MUTED, lw=1.5))  # fmt: skip
  header(fig, "Does a step along the world model's action gradient improve the simulator?")
  fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.03)
  save(fig, out, "fig0_method")


def hbars(ax, labels, wm, rnd, wm_label="Step along the WM gradient", rnd_label="Random direction, same joints"):
  n = len(labels)
  ys = list(range(n))[::-1]
  th = 0.34
  ax.barh([y + th / 2 + 0.02 for y in ys], wm, height=th, color=BLUE, label=wm_label)
  ax.barh([y - th / 2 - 0.02 for y in ys], rnd, height=th, color=RANDOM, label=rnd_label)
  for y, v in zip(ys, wm, strict=True):
    end_label(ax, v, y + th / 2 + 0.02, f"{v:.0f}%", INK, dx=5)
  for y, v in zip(ys, rnd, strict=True):
    end_label(ax, v, y - th / 2 - 0.02, f"{v:.0f}%", MUTED, dx=5)
  ax.set_yticks(ys, labels)
  ax.tick_params(axis="y", labelcolor=INK, labelsize=12.5)
  ax.set_xlim(0, 108)
  ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
  clean(ax, "x")
  ax.spines["left"].set_visible(False)


def fig_improvement(rows, out: Path, h: int = 8, a: float = 0.01) -> None:
  cases = [
    ("Feet on the floor, nothing on the object\nleg actions · body tracking", "free", "wm/body/legs"),
    ("Arms in free space (control)\narm actions · body tracking", "free", "wm/body/arms"),
    ("Hand on the object, contact kept\narm actions · object terms", "hand_object/contact_held", "wm/object/arms"),
    ("Hand on the object, all windows\narm actions · object terms", "hand_object", "wm/object/arms"),
    ("Hand on the object, contact made or broken\narm actions · object terms", "hand_object/contact_changes", "wm/object/arms"),
    ("Hand on the object, one hand only\narm actions · object terms", "hand_object/one_hand", "wm/object/arms"),
    ("Foot on the object\nleg actions · object terms", "foot_object", "wm/object/legs"),
  ]  # fmt: skip
  labels, wm, rnd, ns = [], [], [], []
  for label, group, direction in cases:
    r = rows[(h, group, direction, a)]
    labels.append(label)
    wm.append(num(r, "improve_pct"))
    rnd.append(num(r, "random_improve_pct"))
    ns.append(int(r["windows"]))
  fig, ax = plt.subplots(figsize=(13.33, 7.0))
  hbars(ax, [f"{lab}  (n={n})" for lab, n in zip(labels, ns, strict=True)], wm, rnd)
  header(fig, "A WM-gradient step helps where contact is steady, not where it changes",
         f"Windows whose simulated objective rises by more than 2 noise SD · H = {h} steps, step α = {a}")
  ax.legend(loc="lower right", ncols=1, handlelength=1.2)
  fig.subplots_adjust(left=0.31, right=0.97, top=0.85, bottom=0.07)
  save(fig, out, "fig1_improvement")


def fig_sign_by_contact(views, hs, out: Path) -> None:
  series = [
    ("Feet on floor · body tracking (legs)", "free", "wm/body/legs", BLUE),
    ("Hand on object · object terms (arms)", "hand_object", "wm/object/arms", ORANGE),
    ("Hand contact made/broken · object terms (arms)", "hand_object/contact_changes", "wm/object/arms", AQUA),
    ("Foot on object · object terms (legs)", "foot_object", "wm/object/legs", YELLOW),
  ]
  fig, ax = plt.subplots(figsize=(13.33, 6.6))
  ax.axhline(50, color=MUTED, lw=1)
  ax.annotate("chance", (hs[0], 50), xytext=(0, -14), textcoords="offset points", color=MUTED, fontsize=11)
  for label, group, direction, color in series:
    ys = [views["fd"][(h, group, direction)]["sign_agree_significant_pct"] for h in hs]
    ax.plot(hs, ys, color=color, lw=2.2, marker="o", ms=7, mec=SURFACE, mew=2, label=label, zorder=3)
    end_label(ax, hs[-1], ys[-1], f"{ys[-1]:.0f}%  {label.split(' · ')[0]}", INK2, dx=9)
  ax.set_xscale("log", base=2)
  ax.set_xticks(hs, [str(h) for h in hs])
  ax.set_xlim(hs[0] * 0.85, hs[-1] * 1.18)
  ax.set_ylim(40, 102)
  ax.set_yticks([40, 50, 60, 70, 80, 90, 100], [f"{v}%" for v in (40, 50, 60, 70, 80, 90, 100)])
  ax.set_xlabel("Horizon H (steps of 20 ms)")
  clean(ax)
  header(fig, "Does the simulator move the way the WM says?",
         "Simulated change along the WM gradient has the WM's sign · α = 0.01 central difference, changes above "
         "noise only", ax.get_legend_handles_labels()[0])  # fmt: skip
  fig.subplots_adjust(left=0.07, right=0.80, top=0.74, bottom=0.11)
  save(fig, out, "fig2_sign_by_contact")


def fig_magnitude(views, hs, out: Path) -> None:
  series = [
    ("Body tracking · leg actions", "wm/body/legs", BLUE),
    ("Total objective · all joints", "wm/total/all", ORANGE),
    ("Object terms · arm actions", "wm/object/arms", AQUA),
  ]
  fig, ax = plt.subplots(figsize=(13.33, 6.4))
  ax.axhline(1.0, color=MUTED, lw=1)
  ax.annotate("simulator = WM", (hs[-1], 1.0), xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=11,
              ha="right")  # fmt: skip
  for label, direction, color in series:
    ys = [views["fd"][(h, "all", direction)]["ratio_median"] for h in hs]
    ax.plot(hs, ys, color=color, lw=2.2, marker="o", ms=7, mec=SURFACE, mew=2, label=label, zorder=3)
    end_label(ax, hs[-1], ys[-1], f"×{ys[-1]:.2f}  {label}", INK2, dx=9)
  ax.set_xscale("log", base=2)
  ax.set_xticks(hs, [str(h) for h in hs])
  ax.set_xlim(hs[0] * 0.85, hs[-1] * 1.18)
  ax.set_ylim(0, 1.3)
  ax.set_xlabel("Horizon H (steps of 20 ms)")
  clean(ax)
  header(fig, "The WM promises more than the simulator delivers, increasingly with the horizon",
         "Median simulated / WM-predicted change along the WM gradient (directional derivative), all windows",
         ax.get_legend_handles_labels()[0], ncols=3)  # fmt: skip
  fig.subplots_adjust(left=0.07, right=0.76, top=0.76, bottom=0.11)
  save(fig, out, "fig3_magnitude")


def fig_ascent(views, out: Path) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.0))
  for ax, h in zip(axes, (8, 32), strict=True):
    curve = views["opt"][(h, "all")]
    it = list(range(1, len(curve) + 1))
    wm = [c["dJ_wm_median"] for c in curve]
    sim = [c["dJ_sim_median"] for c in curve]
    ax.plot(it, wm, color=ORANGE, lw=2.2, marker="o", ms=7, mec=SURFACE, mew=2, label="WM predicts", zorder=3)
    ax.plot(it, sim, color=BLUE, lw=2.2, marker="o", ms=7, mec=SURFACE, mew=2, label="Simulator gets", zorder=3)
    end_label(ax, it[-1], wm[-1], f"WM {wm[-1]:.3f}", INK2, dx=9)
    end_label(ax, it[-1], sim[-1], f"sim {sim[-1]:.3f}  ({sim[-1] / wm[-1]:.0%})", INK2, dx=9)
    ax.set_xlim(0.6, len(curve) + 2.6)
    ax.set_xticks(it)
    ax.set_ylim(0, max(wm) * 1.12)
    ax.set_xlabel("Ascent iterate (each 0.01 RMS along the normalised WM gradient)")
    ax.set_title(f"H = {h} steps", fontsize=15)
    clean(ax)
  axes[0].set_ylabel("Median gain in the objective $J_H$")
  axes[0].legend(loc="upper left", handlelength=1.6)
  header(fig, "Climbing the WM objective: what the simulator actually gets",
         "8 normalised gradient steps on the WM's total objective; every iterate replayed in the simulator, "
         "median over all windows")  # fmt: skip
  fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.12, wspace=0.28)
  save(fig, out, "fig4_ascent")


def fig_step_size(rows, hs, alphas, out: Path) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.0), sharey=True)
  for ax, key, title in zip(axes, ("improve_pct", "worse_pct"), ("Improved", "Worsened"), strict=True):
    for a, color in zip(alphas, ALPHA_RAMP, strict=True):
      ys = [num(rows[(h, "all", "wm/total/all", a)], key) for h in hs]
      ax.plot(hs, ys, color=color, lw=2.2, marker="o", ms=7, mec=SURFACE, mew=2, label=f"α = {a:g}", zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(hs, [str(h) for h in hs])
    ax.set_xlim(hs[0] * 0.85, hs[-1] * 1.18)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Horizon H (steps of 20 ms)")
    ax.set_title(title, fontsize=15)
    clean(ax)
  axes[0].legend(loc="upper left", handlelength=1.6)
  header(fig, "Long horizons only tolerate small steps",
         "Share of windows whose simulated objective rises / falls by more than 2 noise SD · total objective, "
         "all joints, all windows")  # fmt: skip
  fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.12, wspace=0.12)
  save(fig, out, "fig5_step_size")


def fig_by_object(rows, out: Path, h: int = 4, a: float = 0.01) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.8), sharey=True)
  for ax, (cls, direction, title) in zip(axes, (
    ("hand_object", "wm/object/arms", "Hand on the object · arm actions"),
    ("foot_object", "wm/object/legs", "Foot on the object · leg actions"),
  ), strict=True):  # fmt: skip
    wm = [num(rows[(h, f"{cls}/{o}", direction, a)], "improve_pct") for o in OBJECTS]
    rnd = [num(rows[(h, f"{cls}/{o}", direction, a)], "random_improve_pct") for o in OBJECTS]
    hbars(ax, [OBJECT_NAMES[o] for o in OBJECTS], wm, rnd)
    ax.set_title(title, fontsize=15)
  axes[1].legend(loc="lower right", handlelength=1.2)
  header(fig, "Per object: hand contact gradients help everywhere, foot contact gradients nowhere",
         f"Share of windows whose object terms rise by more than 2 noise SD · H = {h}, α = {a}")
  fig.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.08, wspace=0.10)
  save(fig, out, "fig6_by_object")


def fig_terms(views, terms, out: Path, h: int = 4, group: str = "hand_object") -> None:
  body = ("root_pos", "root_ori", "body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "joint_limit")
  obj = ("object_pos", "object_ori", "object_lin_vel", "object_ang_vel", "hand_object", "contact")
  names = {
    "root_pos": "root position", "root_ori": "root orientation", "body_pos": "body positions",
    "body_ori": "body orientations", "body_lin_vel": "body linear velocity", "body_ang_vel": "body angular velocity",
    "joint_limit": "joint limits", "object_pos": "object position", "object_ori": "object orientation",
    "object_lin_vel": "object linear velocity", "object_ang_vel": "object angular velocity",
    "hand_object": "hand pose on the object", "contact": "hand-surface contact",
  }  # fmt: skip
  rows = [(t, views["terms"][(h, group, "wm/total/all", t)]) for t in (*body, *obj)]
  fig, ax = plt.subplots(figsize=(13.33, 7.0))
  ys = list(range(len(rows)))[::-1]
  for y, (t, v) in zip(ys, rows, strict=True):
    color = BLUE if t in body else ORANGE
    ax.barh(y, v["sign_agree_pct"], height=0.55, color=color)
    end_label(ax, v["sign_agree_pct"], y, f"{v['sign_agree_pct']:.0f}%   ×{v['ratio_median']:.2f}", INK2, dx=5)
  ax.axvline(50, color=MUTED, lw=1)
  ax.annotate("chance", (50, ys[0]), xytext=(4, 10), textcoords="offset points", color=MUTED, fontsize=11)
  ax.set_yticks(ys, [names[t] for t, _ in rows])
  ax.tick_params(axis="y", labelcolor=INK, labelsize=12.5)
  ax.set_xlim(0, 112)
  ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
  clean(ax, "x")
  ax.spines["left"].set_visible(False)
  ax.legend(handles=[Patch(color=BLUE, label="Body-tracking terms"), Patch(color=ORANGE, label="Object terms")],
            loc="lower right", handlelength=1.2)  # fmt: skip
  header(fig, "With a hand on the object, the object terms are where the WM gradient goes wrong",
         f"Windows where each term's simulated change has the WM's sign (×: median simulated / predicted size) · "
         f"H = {h}, α = 0.01")  # fmt: skip
  fig.subplots_adjust(left=0.20, right=0.97, top=0.84, bottom=0.07)
  save(fig, out, "fig7_terms")


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("run")
  ap.add_argument("out")
  ap.add_argument("--font", help="a TTF/OTF/TTC font file (default DejaVu Sans)")
  ap.add_argument("--font-bold", help="the bold face of --font, for titles")
  args = ap.parse_args()
  run, out = Path(args.run), Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  style(args.font, args.font_bold)
  rows, views, cfg = load(run)
  hs, alphas = cfg["horizons"], cfg["alphas"]
  fig_method(out)
  fig_improvement(rows, out)
  fig_sign_by_contact(views, hs, out)
  fig_magnitude(views, hs, out)
  fig_ascent(views, out)
  fig_step_size(rows, hs, alphas, out)
  fig_by_object(rows, out)
  fig_terms(views, cfg["terms"], out)


if __name__ == "__main__":
  main()
