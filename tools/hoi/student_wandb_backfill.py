"""Copy a DAgger student run's W&B history, logged before the slim dashboard, into a
run of another project under the dashboard's keys, so a resumed training continues
it there (``train_student.py --wandb_project <project>`` resumes the run id saved in
``trainer_state.pt``).

  python tools/hoi/student_wandb_backfill.py <entity>/<project>/<run id> --project supermimic_hoi_dagger

What carries over (per logged row):
  train/{iteration, learner_updates, loss, grad_norm}, system/iteration_s;
  train/action_teacher_MSE: the per-mode MSEs weighted by the mode probabilities
    (the old rows kept only the per-mode values);
  mode/<mode>/{success_rate, mean_episode_s}: the episodes that ended in the logged
    10 iterations (the new rows use a 100-iteration window);
  eval/<name>/...: every evaluation, the teacher's at step 0.
train/mean_HOI_reward, mode/<mode>/mean_failed_episode_s and fail_<mode>/<cause> were
not recorded before, so they start at the resume.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import wandb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from supermimic.student.dagger import eval_dashboard  # noqa: E402

MODES = ("dense", "vr3pt", "planner")


def convert(row: dict, probabilities: tuple[float, ...]) -> dict:
  def get(key: str):
    value = row.get(key)
    return None if value is None or isinstance(value, (dict, str)) else value

  out: dict = {}
  if get("Train/loss") is not None:
    out["train/iteration"] = row["_step"]
    for new, old in (("learner_updates", "updates"), ("loss", "loss"), ("grad_norm", "grad_norm")):
      if get(f"Train/{old}") is not None:
        out[f"train/{new}"] = get(f"Train/{old}")
    mse = [get(f"Train/action_mse/{m}") for m in MODES]
    if None not in mse:
      out["train/action_teacher_MSE"] = sum(p * v for p, v in zip(probabilities, mse, strict=True))
    if get("Train/time/collect_s") is not None and get("Train/time/update_s") is not None:
      out["system/iteration_s"] = get("Train/time/collect_s") + get("Train/time/update_s")
    for m in MODES:
      if get(f"Train/episode/{m}/failed") is not None:
        out[f"mode/{m}/success_rate"] = 1.0 - get(f"Train/episode/{m}/failed")
        out[f"mode/{m}/mean_episode_s"] = get(f"Train/episode/{m}/length_s")
  for name in ("teacher", *MODES):
    out.update(eval_dashboard({k: get(k) for k in row if k.startswith(f"Eval/{name}/all/")}, name))
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("source", help="<entity>/<project>/<run id> of the old run")
  parser.add_argument("--project", required=True, help="destination project (same entity)")
  parser.add_argument("--id", default=None, help="destination run id (default: the source's)")
  args = parser.parse_args()

  api = wandb.Api(timeout=120)
  src = api.run(args.source)
  cfg = src.config.get("dagger_cfg", {})
  probabilities = tuple(cfg.get("inputs", {}).get("mode_probabilities", (0.4, 0.2, 0.4)))
  rows = []
  for row in src.scan_history(page_size=1000):
    out = convert(row, probabilities)
    if out:
      rows.append((row["_step"], out))
  rows.sort(key=lambda r: r[0])
  if not rows:
    raise SystemExit("no rows to copy")
  last = rows[-1][0]
  entity = args.source.split("/")[0]
  run = wandb.init(
    entity=entity, project=args.project, id=args.id or src.id, name=src.name, resume="never",
    config={**src.config, "backfilled_from": args.source, "backfilled_until_step": last},
  )  # fmt: skip
  for step, out in rows:
    run.log(out, step=step)
  run.finish()
  print(f"copied {len(rows)} rows (steps 0..{last}) of {args.source} to {entity}/{args.project}/{run.id}")


if __name__ == "__main__":
  main()
