"""Repeat the student's protected evaluation on saved checkpoints (and the teacher).

  python src/supermimic/scripts/eval_student.py --train-library LIB --eval-library EVAL \
      --teacher CKPT_DIR --repeats 8 --out results.jsonl [--teacher-repeats 0] STUDENT_PT [STUDENT_PT ...]

One JSON line per evaluation: checkpoint, mode, repeat, the ``Eval/<mode>/all/...``
scalars and per-clip verdicts / errors, as ``repeat_eval.py`` writes for the teacher.

``--hints none,oracle,proposer`` plays a contact student's object mode once per hint
source (``supermimic.student.evaluate``); lines carry ``hints``.

``--goals dense,sparse,final,final_free`` plays a depth student's object mode once per
goal and ``--goal-turn-deg A`` turns its goals by A degrees more; lines carry ``goal``,
``goal_turn_deg`` and the per-clip ``goal_*`` lists.

``--gate-max-holds N`` gates the planner's keyframes on completion
(``supermimic.student.condition.KeyframeGate``; N = 0 only measures) and adds the
``gate`` settings and per-clip ``gate_*`` lists to each line.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path


def _record(row: dict, name: str) -> dict:
  table = row[f"Eval/{name}/clips_table"]
  clips = [dict(zip(table.columns, r, strict=True)) for r in table.data]
  err = lambda v: float("nan") if v is None else float(v)  # noqa: E731
  return {
    "scalars": {k: float(v) for k, v in row.items() if k.startswith(f"Eval/{name}/all/")},
    "clip": [c["clip"] for c in clips],
    "type": [c["type"] for c in clips],
    "kind": [c["kind"] for c in clips],
    "scored": [bool(c.get("scored", True)) for c in clips],
    "both": [bool(c["body_and_object_pose_pass"]) for c in clips],
    "both_position": [bool(c["body_and_object_position_pass"]) for c in clips],
    "phc": [bool(c["phc_pass"]) for c in clips],
    "object": [bool(c["object_pose_pass"]) for c in clips],
    "object_position": [bool(c["object_position_pass"]) for c in clips],
    "fell": [bool(c["fell"]) for c in clips],
    "body_err": [err(c["body_err_m/mean"]) for c in clips],
    "object_pos_err": [err(c["object_pos_err_m/mean"]) for c in clips],
    "object_ori_err": [err(c["object_ori_err_deg/mean"]) for c in clips],
    "hand_err": [(err(c["left_hand_err_m/mean"]) + err(c["right_hand_err_m/mean"])) / 2 for c in clips],
    **{k: [c[k] for c in clips] for k in clips[0] if k.startswith(("gate_", "goal_"))},
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--train-library", required=True)
  ap.add_argument("--eval-library", required=True)
  ap.add_argument("--teacher", required=True, help="teacher checkpoint directory")
  ap.add_argument("--repeats", type=int, default=8)
  ap.add_argument("--teacher-repeats", type=int, default=0)
  ap.add_argument("--modes", default="vr3pt,object", help="e.g. vr3pt,planner,object for objgoal, dense,vr3pt,planner for the 27k student")
  ap.add_argument("--num-envs", type=int, default=128, help="training-env worlds (only for the teacher's context)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--gate-max-holds", type=int, help="gate the planner's keyframes (0: only measure)")
  ap.add_argument("--gate-hand-m", type=float, default=0.15)
  ap.add_argument("--gate-object-m", type=float, default=0.15)
  ap.add_argument("--gate-rewind-s", type=float, default=1.0)
  ap.add_argument("--init-noise-scale", type=float, default=0.0, help="flow init noise x N(0, I); 0 = deterministic")
  ap.add_argument("--denoise-steps", type=int, help="Euler steps of the flow sampler (default: the checkpoint's)")
  ap.add_argument("--hints", default="none,oracle,proposer", help="object-mode hint sources of contact students")
  ap.add_argument("--goals", default="dense,sparse,final,final_free", help="object-mode goals of depth students")
  ap.add_argument("--goal-turn-deg", type=float, default=0.0, help="extra turn of a depth student's object goals")
  ap.add_argument("students", nargs="*")
  args = ap.parse_args()

  from supermimic.scripts.train_utils import setup_device
  from supermimic.student.condition import MODES, OBJECT, KeyframeGate
  from supermimic.student.dagger import DaggerCfg, DaggerRunner, eval_name, load_student
  from supermimic.student.evaluate import summary
  from supermimic.student.teacher import TeacherCfg

  device = setup_device(None)
  cfg = DaggerCfg(
    train_library=args.train_library, eval_library=args.eval_library, teacher=TeacherCfg(checkpoint=args.teacher),
    num_envs=args.num_envs, sampling="uniform",
  )  # fmt: skip
  runner = DaggerRunner(cfg, device)
  ev = runner.evaluator
  out = Path(args.out)
  for rep in range(args.teacher_repeats):
    t0 = time.time()
    row = ev.run_teacher()
    rec = {"ckpt": "teacher", "mode": "teacher", "rep": rep, **_record(row, "teacher")}
    with out.open("a") as f:
      f.write(json.dumps(rec) + "\n")
    print(f"[REPEAT] {summary(row, 'teacher')} #{rep} ({time.time() - t0:.0f} s)", flush=True)
  modes = [MODES.index(m) for m in args.modes.split(",")]
  gate = None
  if args.gate_max_holds is not None:
    gate = KeyframeGate(args.gate_hand_m, args.gate_object_m, args.gate_rewind_s, args.gate_max_holds)
  for path in args.students:
    student = load_student(path, device)
    if args.denoise_steps:
      student.cfg.num_denoise_steps = args.denoise_steps
    hints = args.hints.split(",") if student.cfg.contact_limbs else ["none"]
    goals = args.goals.split(",") if student.cfg.depth else ["dense"]
    runs = [(m, h, g) for m in modes for h in (hints if m == OBJECT else ["none"]) for g in (goals if m == OBJECT else ["dense"])]
    for mode, hint, goal in runs:
      name = eval_name(mode, hint if goal == "dense" else goal)
      turn = args.goal_turn_deg if mode == OBJECT and student.cfg.depth else 0.0
      for rep in range(args.repeats):
        t0 = time.time()
        row = ev.run_student(
          student, mode, gate, args.init_noise_scale, hints=hint, goal=goal, goal_turn=math.radians(turn)
        )
        rec = {"ckpt": path, "mode": MODES[mode], "hints": hint, "rep": rep, "init_noise_scale": args.init_noise_scale}
        rec["denoise_steps"] = student.cfg.num_denoise_steps
        rec |= {"goal": goal, "goal_turn_deg": turn}
        rec |= _record(row, name)
        if gate is not None:
          rec["gate"] = vars(gate)
        with out.open("a") as f:
          f.write(json.dumps(rec) + "\n")
        print(f"[REPEAT] {path} {summary(row, name)} #{rep} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
  main()
