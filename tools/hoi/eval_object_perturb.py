"""Evaluate the student (and the teacher) with the object moved off its reference start, or heavier.

  python tools/hoi/eval_object_perturb.py run --train-lib LIB --eval-lib EVAL --teacher CKPT_DIR \
      --student STUDENT_PT --out results.jsonl [--policies dense,vr3pt,planner,teacher] \
      [--groups base,offset,yaw,mass] [--offsets 0.05,0.1,0.2,0.3] [--directions away,left,right] \
      [--yaws 15,30] [--masses 0.5,1.5,2,3] [--base-repeats 2] [--repeats 1]
  python tools/hoi/eval_object_perturb.py summarize results.jsonl [...] [--by type]

Conditions, each one protected evaluation per policy (``StudentEvaluator``: one world
per held-out clip, nominal physics, no early terminations):

  base           nominal, ``--base-repeats`` times (the eval-noise floor)
  <dir>_<d>      the object starts d m off its reference start pose: ``away`` from the
                 reference pelvis in the ground plane, ``toward`` it, or to its ``left`` /
                 ``right`` (``HoiMotionCommandCfg.object_start_offset``); the reference,
                 and so every input the policies get from it, is unchanged
  yaw_<+-a>      the object starts turned by a degrees about the vertical
  mass_<s>       the object's mass and inertia x s (training drew 0.5-1.5)

Per clip, besides the standard verdicts:

  goal_err_m     object position error at the clip's last scored frame: did the object
                 end where the reference puts it
  rel_err_m      the object's displacement over the clip against the reference's
                 displacement: did the robot do the interaction, wherever the object started
  start_off_m    object position error at the first scored frame
  reach          share of the frames where the reference has a hand on the object in which
                 that hand's nearest probe is within 3 cm of the object surface
                 (``reach_frames``: how many such frames)
  start_pen_m    how deep the robot's reset pose (the reference's) sits in the moved
                 object, on the object SDF; clips deeper than 2 cm are left out of the
                 summary and counted as ``blocked``

``run`` appends one JSON line per (condition, policy, repeat) and skips those already in
--out, so a requeued job continues. ``summarize`` prints per condition and policy, over
the scored clips that are not blocked, the rates of joint pass (body + object pose),
position-only pass, phc pass, falls, goal pass (goal_err < 0.2 m) and interaction pass
(rel_err < 0.2 m), and the reach; ``<dir>`` rows of one distance are also pooled.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REACH_M = 0.03
"""A hand reaches the object when its nearest probe is this close to the surface."""
BLOCK_M = 0.02
"""A clip whose reset pose sits deeper than this in the moved object is left out."""
GOAL_M = 0.2
"""Goal and interaction pass: the error at the end is below this (the eval's object position bound)."""
EXTRA_KEYS = ("goal_err_m", "rel_err_m", "start_off_m", "reach", "reach_frames")
DIRECTIONS = {"away": (1.0, 0.0), "toward": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}
POLICIES = ("dense", "vr3pt", "planner", "teacher")
FIELDS = {
  "scored": "scored", "both": "body_and_object_pose_pass", "both_position": "body_and_object_position_pass",
  "phc": "phc_pass", "object_position": "object_position_pass", "fell": "fell", "body_err": "body_err_m/mean",
  "object_pos_err": "object_pos_err_m/mean", **{k: k for k in EXTRA_KEYS}, "start_pen_m": "start_pen_m",
}  # fmt: skip
"""Record key -> per-clip field of ``HoiEvaluator.last_clips``."""


@dataclass(frozen=True)
class Condition:
  name: str
  offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """(radial m, lateral m, yaw deg), see ``supermimic.hoi.command.offset_object_start``."""
  mass: float = 1.0
  rep: int = 0


def conditions(
  groups: list[str],
  offsets: list[float],
  directions: list[str],
  yaws: list[float],
  masses: list[float],
  base_repeats: int,
  repeats: int,
) -> list[Condition]:
  """The conditions to run, in order: base, offsets (small first), yaws, masses."""
  out = []
  if "base" in groups:
    out += [Condition("base", rep=r) for r in range(base_repeats)]
  for r in range(repeats):
    if "offset" in groups:
      for d in offsets:
        for name in directions:
          radial, lateral = DIRECTIONS[name]
          out.append(Condition(f"{name}_{d:g}", (radial * d, lateral * d, 0.0), rep=r))
    if "yaw" in groups:
      for a in yaws:
        out += [Condition(f"yaw_{s * a:+g}", (0.0, 0.0, s * a), rep=r) for s in (1, -1)]
    if "mass" in groups:
      out += [Condition(f"mass_{m:g}", mass=m, rep=r) for m in masses]
  return out


def clip_extras(
  obj: np.ndarray, ref: np.ndarray, gap: np.ndarray, contact: np.ndarray, valid: np.ndarray, reach_m: float = REACH_M
) -> dict:
  """Perturbation metrics of one clip (see the module doc) from its per-step series:
  object and reference object positions ``(T, 3)``, each hand's nearest-probe gap
  ``(T, 2)``, the reference's hand contact labels ``(T, 2)`` (1: on the object) and the
  scored-frame mask ``(T,)``."""
  if not valid.any():
    return {k: None for k in EXTRA_KEYS}
  o, r = obj[valid], ref[valid]
  touch = contact[valid] == 1
  frames = int(touch.sum())
  return {
    "goal_err_m": float(np.linalg.norm(o[-1] - r[-1])),
    "rel_err_m": float(np.linalg.norm((o[-1] - o[0]) - (r[-1] - r[0]))),
    "start_off_m": float(np.linalg.norm(o[0] - r[0])),
    "reach": float((touch & (gap[valid] < reach_m)).sum() / frames) if frames else None,
    "reach_frames": frames,
  }


# ----------------------------------------------------------------------- summary


def _rate(values: list) -> float:
  return float(np.mean(values)) if values else float("nan")


def summarize_rows(rows: list[dict], by: str | None = None) -> list[dict]:
  """One summary per (condition, policy[, clip ``by`` field]) over the scored, unblocked
  clips of every repeat; offset conditions of one distance are also pooled as
  ``<d> pooled``."""
  groups: dict[tuple, list[tuple[dict, int]]] = defaultdict(list)
  for r in rows:
    names = [r["cond"]]
    head, _, dist = r["cond"].partition("_")
    if head in DIRECTIONS:
      names.append(f"{dist} pooled")
    for i in range(len(r["clip"])):
      for name in names:
        groups[(name, r["policy"], r[by][i] if by else "all")].append((r, i))
  out = []
  for (cond, policy, part), items in groups.items():
    scored = [(r, i) for r, i in items if r["scored"][i]]
    kept = [(r, i) for r, i in scored if (r["start_pen_m"][i] or 0.0) <= BLOCK_M]
    frames = sum(r["reach_frames"][i] or 0 for r, i in kept)
    reached = sum((r["reach"][i] or 0.0) * (r["reach_frames"][i] or 0) for r, i in kept)
    runs = len({(r["cond"], r["rep"]) for r, _ in items})
    out.append({
      "cond": cond, "policy": policy, "part": part, "runs": runs,
      "clips": len(kept) / runs, "blocked": (len(scored) - len(kept)) / runs,
      "joint": _rate([r["both"][i] for r, i in kept]),
      "position": _rate([r["both_position"][i] for r, i in kept]),
      "phc": _rate([r["phc"][i] for r, i in kept]),
      "fell": _rate([r["fell"][i] for r, i in kept]),
      "goal": _rate([r["goal_err_m"][i] < GOAL_M for r, i in kept]),
      "interact": _rate([r["rel_err_m"][i] < GOAL_M for r, i in kept]),
      "reach": reached / frames if frames else float("nan"),
      "goal_err_med": float(np.median([r["goal_err_m"][i] for r, i in kept])) if kept else float("nan"),
    })  # fmt: skip
  return out


def _cond_order(name: str) -> tuple:
  head, _, rest = name.partition("_")
  if name == "base":
    return (0, 0.0, "")
  if name.endswith(" pooled"):
    return (1, float(name.split()[0]), "~")
  if head in DIRECTIONS:
    return (1, float(rest), head)
  if head == "yaw":
    return (2, abs(float(rest)), rest)
  return (3, float(rest), "")


def print_summary(summary: list[dict]) -> None:
  cols = ("joint", "position", "phc", "fell", "goal", "interact", "reach")
  print(f"{'condition':<16}{'policy':<9}{'part':<12}{'runs':>5}{'clips':>7}{'blkd':>6}"
        + "".join(f"{c:>9}" for c in cols) + f"{'goal_med':>10}")  # fmt: skip
  policy_rank = {p: i for i, p in enumerate(POLICIES)}
  for s in sorted(summary, key=lambda s: (_cond_order(s["cond"]), s["part"], policy_rank.get(s["policy"], 9))):
    print(f"{s['cond']:<16}{s['policy']:<9}{s['part']:<12}{s['runs']:>5}{s['clips']:>7.1f}{s['blocked']:>6.1f}"
          + "".join(f"{100 * s[c]:>8.1f}%" for c in cols) + f"{s['goal_err_med']:>10.3f}")  # fmt: skip


# ---------------------------------------------------------------------- evaluation


def make_evaluator(teacher, train_library: str, eval_library: str, inputs_cfg, shape_points, physics, contract, device):
  """A ``StudentEvaluator`` that also records what ``clip_extras`` and the start
  penetration need."""
  import torch

  from supermimic.hoi.geometry import hand_object_features, hand_probes
  from supermimic.student.evaluate import StudentEvaluator

  class PerturbEvaluator(StudentEvaluator):
    def __init__(self):
      super().__init__(
        teacher, train_library, eval_library, inputs_cfg, shape_points,
        physics=physics, action_contract=contract, device=device,
      )  # fmt: skip
      self.probes, self.radii = hand_probes(device)
      self.start_pen = np.zeros(len(self.meta))

    def _record(self, rec, valid, robot, obj, origins) -> None:
      super()._record(rec, valid, robot, obj, origins)
      lib, t, d = self.cmd.lib, self.cmd.time_steps, robot.data
      gap, _ = hand_object_features(
        lib, self.probes, self.radii, self.cmd.world_variant, d.body_link_pos_w[:, self.wrists],
        d.body_link_quat_w[:, self.wrists], obj.data.root_link_pos_w, obj.data.root_link_quat_w, d.root_link_quat_w,
      )  # fmt: skip
      rec.setdefault("x_gap", []).append(gap.min(dim=-1).values)
      rec.setdefault("x_obj", []).append(obj.data.root_link_pos_w - origins)
      rec.setdefault("x_ref", []).append(lib.object_pos_w[t])
      rec.setdefault("x_contact", []).append(lib.hand_contact[t])

    def _report(self, rec, diverged, wandb, extra=None) -> dict:
      x = {k: torch.stack(rec.pop(k)).cpu().numpy() for k in [k for k in rec if k.startswith("x_")]}
      valid = torch.stack(rec["valid"]).cpu().numpy()
      extra = extra or [{} for _ in self.meta]
      extra = [
        e | clip_extras(x["x_obj"][:, c], x["x_ref"][:, c], x["x_gap"][:, c], x["x_contact"][:, c], valid[:, c])
        | {"start_pen_m": float(self.start_pen[c])}
        for c, e in enumerate(extra)
      ]
      return super()._report(rec, diverged, wandb, extra)

  return PerturbEvaluator()


def start_penetration(ev, offset: tuple[float, float, float]) -> np.ndarray:
  """How deep (m, <= 0 when clear) each world's reset robot pose, the reference's at
  its start frame, sits in its object moved by ``offset``."""
  import torch
  from mjlab.utils.forward_kinematics import ForwardKinematics
  from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

  from supermimic.hoi.command import offset_object_start, robot_object_points
  from supermimic.hoi.geometry import sdf_query

  cmd, lib, motion = ev.cmd, ev.cmd.lib, ev.cmd.motion
  m, ix, dev = ev.env.unwrapped.sim.mj_model, cmd.robot.indexing, cmd.device
  pts, rad, body = robot_object_points(m, ix.body_ids.tolist(), ix.geom_ids.tolist())
  bodies = sorted(set(body.tolist()))
  fk = ForwardKinematics(
    m, torch.tensor(ix.body_ids.tolist()), torch.tensor(ix.joint_q_adr.tolist()), torch.tensor(bodies, dtype=torch.long),
    device=dev,
  )
  slot = torch.tensor([bodies.index(b) for b in body], device=dev)
  pts = torch.tensor(pts, dtype=torch.float32, device=dev)
  rad = torch.tensor(rad, dtype=torch.float32, device=dev)
  f = lib.bin_start[lib.clip_first_bin]
  n, k = len(f), len(slot)
  opos, oquat = offset_object_start(lib.object_pos_w[f], lib.object_quat_w[f], motion.root_pos_w[f], offset)
  z3, zj = torch.zeros(n, 3, device=dev), torch.zeros_like(motion.joint_pos[f])
  pos, quat, _, _ = fk(motion.root_pos_w[f], motion.root_quat_w[f], motion.joint_pos[f], z3, z3, zj)
  world = pos[:, slot] + quat_apply(quat[:, slot], pts.expand(n, k, 3))
  local = quat_apply_inverse(oquat[:, None, :].expand(n, k, 4), world - opos[:, None, :])
  phi, _ = sdf_query(lib, lib.frame_variant[f], local)
  return (rad - phi).max(dim=-1).values.cpu().numpy()


def set_mass_scale(ev, scale: float) -> None:
  """Every world's object mass and inertia: its variant's nominal values x ``scale``
  (``supermimic.hoi.mdp.activate_object_variants`` with a fixed scale), then the derived
  constants (subtree masses, inverse weights, ...) recomputed as mjlab's event manager
  does after an event that writes these fields: without that the solver keeps the old
  mass's constants and diverges."""
  import torch
  from mjlab.managers.event_manager import recompute_groups

  from supermimic.hoi.library import read_variants

  variants = read_variants(ev.library)
  wv, dev = ev.cmd.world_variant, ev.cmd.device
  body = int(ev.cmd.object.indexing.body_ids[0])
  model = ev.env.unwrapped.sim.model
  mass = torch.tensor([v.mass for v in variants], dtype=torch.float32, device=dev)[wv]
  inertia = torch.tensor([v.inertia for v in variants], dtype=torch.float32, device=dev)[wv]
  model.body_mass[:, body] = mass * scale
  model.body_inertia[:, body] = inertia * scale
  sim = ev.env.unwrapped.sim
  sim.recompute_constants(recompute_groups(("body_mass", "body_inertia"), sim.mj_model))


def _floats(s: str) -> list[float]:
  return [float(x) for x in s.split(",") if x]


def run(args) -> None:
  import torch

  from supermimic.scripts.train_utils import setup_device
  from supermimic.student import model as M
  from supermimic.student.condition import MODES, StudentInputsCfg
  from supermimic.student.dagger import DaggerCfg, DaggerRunner, load_student
  from supermimic.student.evaluate import summary
  from supermimic.student.teacher import TeacherCfg

  policies = args.policies.split(",")
  if unknown := set(policies) - set(POLICIES):
    raise ValueError(f"unknown policies {sorted(unknown)}; choose from {POLICIES}")
  conds = conditions(
    args.groups.split(","), _floats(args.offsets), args.directions.split(","), _floats(args.yaws),
    _floats(args.masses), args.base_repeats, args.repeats,
  )  # fmt: skip
  out = Path(args.out)
  done = set()
  if out.exists():
    done = {(r["cond"], r["policy"], r["rep"]) for r in map(json.loads, out.read_text().splitlines()) if r}
  todo = [(c, p) for c in conds for p in policies if (c.name, p, c.rep) not in done]
  print(f"[INFO] {len(conds)} conditions x {len(policies)} policies, {len(todo)} evaluations to run", flush=True)
  if not todo:
    return

  device = setup_device(None)
  payload = torch.load(args.student, map_location="cpu", weights_only=False)
  cfg = DaggerCfg(
    train_library=args.train_lib, eval_library=None, teacher=TeacherCfg(checkpoint=args.teacher),
    num_envs=args.num_envs, sampling="uniform", model=M.StudentModelCfg(**payload["model_cfg"]),
    inputs=StudentInputsCfg(**payload["inputs_cfg"]),
  )  # fmt: skip
  runner = DaggerRunner(cfg, device)
  ev = make_evaluator(
    runner.teacher, cfg.train_library, args.eval_lib, cfg.inputs, runner.shape_points, cfg.physics,
    cfg.action_contract, device,
  )  # fmt: skip
  student = load_student(args.student, device)
  cmd_cfg = ev.cmd.cfg
  current = None
  for cond, policy in todo:
    if cond != current:
      cmd_cfg.object_start_offset = cond.offset
      set_mass_scale(ev, cond.mass)
      ev.start_pen = start_penetration(ev, cond.offset)
      current = cond
    t0 = time.time()
    if policy == "teacher":
      row = ev.run_teacher()
    else:
      row = ev.run_student(student, MODES.index(policy))
    clips = ev.last_clips
    rec = {
      "cond": cond.name, "offset": list(cond.offset), "mass": cond.mass, "policy": policy, "rep": cond.rep,
      "student": args.student, "teacher": args.teacher,
      "clip": [c["clip"] for c in clips], "type": [c["type"] for c in clips], "kind": [c["kind"] for c in clips],
      **{k: [c.get(src) for c in clips] for k, src in FIELDS.items()},
    }  # fmt: skip
    with out.open("a") as f:
      f.write(json.dumps(rec) + "\n")
    blocked = int((ev.start_pen > BLOCK_M).sum())
    print(f"[PERTURB] {cond.name} #{cond.rep} {summary(row, policy)} blocked {blocked} ({time.time() - t0:.0f} s)",
          flush=True)  # fmt: skip


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  r = sub.add_parser("run")
  r.add_argument("--train-lib", required=True)
  r.add_argument("--eval-lib", required=True)
  r.add_argument("--teacher", required=True, help="teacher checkpoint directory")
  r.add_argument("--student", required=True, help="student.pt")
  r.add_argument("--out", required=True)
  r.add_argument("--policies", default=",".join(POLICIES))
  r.add_argument("--groups", default="base,offset,yaw,mass")
  r.add_argument("--offsets", default="0.05,0.1,0.2,0.3", help="metres")
  r.add_argument("--directions", default="away,left,right", help=f"of {list(DIRECTIONS)}")
  r.add_argument("--yaws", default="15,30", help="degrees, each run both ways")
  r.add_argument("--masses", default="0.5,1.5,2,3", help="x nominal")
  r.add_argument("--base-repeats", type=int, default=2)
  r.add_argument("--repeats", type=int, default=1, help="of every perturbed condition")
  r.add_argument("--num-envs", type=int, default=128, help="training-env worlds (only for the teacher's context)")
  s = sub.add_parser("summarize")
  s.add_argument("results", nargs="+")
  s.add_argument("--by", choices=("type", "kind"), help="also split by the clip's object type or hand/foot kind")
  args = ap.parse_args()
  if args.cmd == "run":
    run(args)
    return
  rows = [json.loads(line) for p in args.results for line in Path(p).read_text().splitlines() if line]
  print_summary(summarize_rows(rows, args.by))


if __name__ == "__main__":
  main()
