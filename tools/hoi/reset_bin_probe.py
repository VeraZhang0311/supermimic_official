"""Probe chosen reset bins of an HOI run: which clip and frames each bin is, and how the
run's starting policy does when it starts there in the training env.

The env, runner and ``init_from`` weights are built as the run's training starts, from
its W&B config, optionally with its protected evaluator (``--eval-lib``) so a side
effect of building the eval env would show. The normalizers stay the checkpoint's and
the reset sampler is off. For each probed bin, every world hosting the bin's object
variant restarts in that bin after each episode (the other worlds draw uniformly from
their own variant's bins). Per episode: how it ended, its length, its return, and
which object error ended it.

``--sampler-states`` adds the reset sampler's V, sample count and summed focus of the
probed bins from trainer states (``label=path``).

  python reset_bin_probe.py --wandb-run ENT/PROJ/ID --train-lib LIB --bins 2784,2618 --out OUT \\
      [--eval-lib LIB] [--steps 500] [--sampler-states r2=RUN/trainer_state.pt,...]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

OUTCOMES = ("complete", "bad_object", "fall", "other")


def build_runner(args, device):
  import wandb
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401
  from supermimic.hoi.env_cfg import configure_hoi_env, configure_hoi_physics
  from supermimic.runners.run_config import load_runner_cfg
  from supermimic.runners.supermimic_runner import SuperMimicRunner
  from supermimic.scripts.train_utils import create_env

  cfg = load_runner_cfg(wandb.Api().run(args.wandb_run).config)
  init = Path(cfg.init_from)
  cfg.eval_motion_file = args.eval_lib or None
  cfg.init_from = None
  env_cfg = load_env_cfg("SuperMimic-HOI-G1", play=False)
  configure_hoi_env(env_cfg, args.train_lib)
  configure_hoi_physics(env_cfg, cfg.hoi_physics, push=cfg.hoi_push, action_contract=cfg.hoi_action_contract)
  env_cfg.commands["motion"].sampling_mode = "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
  env = create_env(env_cfg, args.num_envs, device)
  runner = SuperMimicRunner(env=env, cfg=cfg, task_id="SuperMimic-HOI-G1", device=device)
  runner._init_from_weights(init)
  return runner, init


def bin_table(runner, train_lib: str, bins: list[int]) -> list[dict]:
  cmd = runner.motion_cmd
  lib = cmd.lib
  ends = np.load(Path(train_lib) / "motion_ends.npy")
  names = json.loads((Path(train_lib) / "motion_names.json").read_text())
  names = list(names.values()) if isinstance(names, dict) else list(names)
  dt = runner.env.unwrapped.step_dt
  depth = cmd.reference_penetration
  wv = cmd.world_variant
  rows = []
  for b in bins:
    lo, hi = int(lib.bin_start[b]), int(lib.bin_end[b])
    c = int(np.searchsorted(ends, lo, side="right"))
    s = 0 if c == 0 else int(ends[c - 1])
    v = int(lib.bin_variant[b])
    first = int(lib.clip_first_bin[c])
    last = int(lib.clip_first_bin[c + 1]) - 1 if c + 1 < len(ends) else lib.bin_count - 1
    hc = lib.hand_contact[lo:hi]
    rows.append({
      "bin": b, "clip": c, "clip_name": names[c] if c < len(names) else "?", "variant": lib.variants[v].name,
      "bin_in_clip": f"{b - first + 1}/{last - first + 1}", "frames": f"{lo - s}-{hi - s - 1} of {int(ends[c]) - s}",
      "seconds": f"{(lo - s) * dt:.2f}-{(hi - s) * dt:.2f}",
      "held_share": float((hc == 1).any(-1).float().mean()),
      "object_z": float(lib.object_pos_w[lo, 2]), "object_speed": float(lib.object_lin_vel_w[lo].norm()),
      "ref_penetration_max": float(depth[lo:hi].max()),
      "variant_worlds": int((wv == v).sum()), "variant_bins": int((lib.bin_variant == v).sum()),
    })  # fmt: skip
  return rows


def sampler_rows(states: dict[str, str], bins: list[int]) -> dict[str, list[dict]]:
  out = {}
  for label, path in states.items():
    s = torch.load(path, map_location="cpu", weights_only=False)["sampler"]
    value, count, effort = s["value"].float(), s["count"].float(), s["effort"].double()
    rank = value.argsort().argsort()
    share = effort / effort.sum()
    out[label] = [{"bin": b, "value": float(value[b]), "value_rank": int(rank[b]), "count": float(count[b]),
                   "effort_share": float(share[b]), "effort_rank": int(share.argsort(descending=True).argsort()[b])}
                  for b in bins]  # fmt: skip
    top = share.argsort(descending=True)[:8].tolist()
    out[label].append({"top_effort_bins": top, "top_effort_shares": [round(float(share[i]), 4) for i in top]})
  return out


def probe(runner, b: int, steps: int, trace: int) -> dict:
  env = runner.env.unwrapped
  cmd = runner.motion_cmd
  lib = cmd.lib
  tm = env.termination_manager
  gamma = runner.cfg.return_sampler.gamma
  v_max = runner.wm_env.max_step_reward / (1.0 - gamma)
  probs = torch.zeros(lib.bin_count, device=runner.device)
  probs[b] = 1.0
  cmd.set_sampling_distribution(probs)
  watch = cmd.world_variant == lib.bin_variant[b]
  captured = {}
  process = runner.logger.process_env_step

  def capture(rewards, terminated, extras):
    captured["r"] = rewards.to(runner.device).float().reshape(-1)
    return process(rewards, terminated, extras)

  runner.logger.process_env_step = capture
  runner.env.reset()
  runner._seed_sim_history()
  n = env.num_envs
  length = torch.zeros(n, device=runner.device, dtype=torch.long)
  ret = torch.zeros(n, device=runner.device)
  disc = torch.zeros(n, device=runner.device)
  start_ok = lib.frame_bin[cmd.time_steps] == b
  first = torch.ones(n, dtype=torch.bool, device=runner.device)  # still in its first episode
  sums = torch.zeros(trace, 2, device=runner.device)
  counts = torch.zeros(trace, device=runner.device)
  episodes = []
  names = set(tm.active_terms)

  def term(name):
    return tm.get_term(name).bool() if name in names else torch.zeros(n, dtype=torch.bool, device=runner.device)

  for _ in range(steps):
    runner.step()
    r = captured["r"]
    ret += r
    disc += gamma**length.float() * r
    errs = env._hoi_step_terms.values["termination"]  # (n, 2): object pos and ori error / threshold
    rows = watch & first & start_ok & (length < trace)
    if bool(rows.any()):
      idx = length[rows]
      sums.index_add_(0, idx, errs[rows].float())
      counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float))
    length += 1
    done = (tm.terminated | tm.time_outs).bool()
    ended = done & watch
    if bool(ended.any()):
      complete = term("motion_end") | term("time_out")
      bad = term("bad_object") & ~complete
      fall = (term("anchor_pos") | term("anchor_ori")) & ~complete & ~bad
      for i in ended.nonzero().flatten().tolist():
        outcome = "complete" if complete[i] else "bad_object" if bad[i] else "fall" if fall[i] else "other"
        episodes.append({"start_ok": bool(start_ok[i]), "length": int(length[i]), "return": float(ret[i]),
                         "disc_return": float(disc[i]), "outcome": outcome, "pos_err": float(errs[i, 0]),
                         "ori_err": float(errs[i, 1])})  # fmt: skip
    length[done] = 0
    ret[done] = 0.0
    disc[done] = 0.0
    first &= ~done
    start_ok = torch.where(done, lib.frame_bin[cmd.time_steps] == b, start_ok)
  runner.logger.process_env_step = process
  eps = [e for e in episodes if e["start_ok"]]
  dt = env.step_dt
  res = {"bin": b, "worlds": int(watch.sum()), "episodes": len(eps), "episodes_elsewhere": len(episodes) - len(eps)}
  if eps:
    lengths = np.array([e["length"] for e in eps])
    res.update({
      **{f"{o}_rate": float(np.mean([e["outcome"] == o for e in eps])) for o in OUTCOMES},
      "length_s_mean": float(lengths.mean() * dt), "length_s_p10_p50_p90": [float(x) for x in np.percentile(lengths, [10, 50, 90]) * dt],
      "disc_return_over_vmax": float(np.mean([e["disc_return"] for e in eps]) / v_max),
      "ended_by_pos_err": float(np.mean([e["pos_err"] > 1 for e in eps if e["outcome"] == "bad_object"] or [np.nan])),
      "ended_by_ori_err": float(np.mean([e["ori_err"] > 1 for e in eps if e["outcome"] == "bad_object"] or [np.nan])),
    })  # fmt: skip
  c = counts.clamp(min=1)[:, None]
  res["error_trace_every_5_steps"] = [[round(float(x), 3) for x in row] for row in (sums / c)[::5].tolist()]
  res["trace_counts_every_5_steps"] = [int(x) for x in counts[::5].tolist()]
  return res


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  for a in ("--wandb-run", "--train-lib", "--bins", "--out"):
    ap.add_argument(a, required=True)
  ap.add_argument("--eval-lib", default=None, help="also build the run's protected evaluator on this library")
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--steps", type=int, default=500, help="env steps per probed bin")
  ap.add_argument("--trace", type=int, default=100, help="steps of the object-error trace after the first reset")
  ap.add_argument("--sampler-states", default="", help="label=trainer_state.pt,...")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(args.seed)
  bins = [int(b) for b in args.bins.split(",")]
  t0 = time.time()
  runner, init = build_runner(args, "cuda:0")
  if hasattr(runner, "_pending_norm_updates"):
    runner._flush_normalization = runner._pending_norm_updates.clear
  else:
    print("[WARN] this code has no _pending_norm_updates; normalizers are not frozen", flush=True)
  runner._sampler = None
  result = {"args": vars(args), "init_from": str(init), "bins": bin_table(runner, args.train_lib, bins)}
  for row in result["bins"]:
    print("[bin]", json.dumps(row), flush=True)
  if args.sampler_states:
    states = dict(x.split("=", 1) for x in args.sampler_states.split(","))
    result["sampler"] = sampler_rows(states, bins)
    for label, rows in result["sampler"].items():
      for row in rows:
        print(f"[sampler {label}]", json.dumps(row), flush=True)
  result["probes"] = []
  with torch.inference_mode():
    for b in bins:
      t = time.time()
      res = probe(runner, b, args.steps, args.trace)
      result["probes"].append(res)
      print(f"[probe {time.time() - t:.0f} s]", json.dumps({k: v for k, v in res.items() if "trace" not in k}), flush=True)
      (out / "probe.json").write_text(json.dumps(result, indent=1))
  print(f"[done] {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
  main()
