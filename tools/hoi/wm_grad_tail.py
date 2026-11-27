"""Per-rollout gradient tail of the BPTT actor update, and what a cap at k x median keeps.

The redraw test of Dang & Edelkamp (2026, "Trust what repeats: capped world-model
policy gradients for humanoid motion tracking") on the HOI teacher:

- Imagination starts are drawn as training draws them: a replay buffer refilled by
  the checkpoint's own policy. Resets follow a reset sampler warmed on that policy's
  own returns, or one loaded from a trainer state. The actor and world-model
  normalizers stay the checkpoint's.
- Every start is imagined twice under independent sensor noise with the training
  objective: closed loop, survival masking and the critic's bootstrap (Eq. 1).
  An actor that reads ``rep_state`` (the HOI teacher) gets no sensor noise, so its
  two draws are identical and only the distribution and contact tables mean anything.
- For every rollout b we take its action gradient g_{b,t} = dJ_b / da_{b,t} (the total
  derivative, through the policy's later actions) and its norm G_b = |g_b|.

Reported with G in units of its batch median:

- The distribution: rollouts, sum G and sum G^2 per band.
- The worth, E[<g, g'> / G | band]: the part of a rollout's gradient that the redraw
  from the same start repeats (their Eq. 3).
- Per cap k: rollouts capped, and the share of sum G and of the summed worth the cap
  removes; also the energy E[min(G, k med)^2] / med^2 it leaves, which above a few
  medians is mostly noise.
- What each band is made of: reference hand and foot contacts with the object, and
  whether a contact is made or broken within the window.
- How well the critic's value at the start predicts G. Their start draw is built on
  this.

  python tools/hoi/wm_grad_tail.py --wandb-run ENT/PROJ/ID --train-lib LIB --ckpt DIR \\
      --out OUT [--horizons 32,64] [--sampler-state RUN_DIR/trainer_state.pt]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

BANDS = (0.0, 1.0, 3.0, 5.0, 10.0, 30.0, math.inf)
CAPS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)
GROUPS = ("free", "hand_held", "hand_change", "foot_object")
"""Reference contacts in a rollout's frames: no hand or foot on the object; a hand on
it throughout or for part of the window, never made or broken (held); a hand contact
made or broken; a foot on the object at some frame (with or without a hand)."""


# ------------------------------------------------------------------ statistics


def band_of(r: np.ndarray) -> np.ndarray:
  return np.searchsorted(np.asarray(BANDS[1:-1]), r, side="right")


def contact_group(hand_any, hand_change, foot_any) -> np.ndarray:
  g = np.zeros(hand_any.shape, np.int64)
  g[hand_any & ~hand_change] = 1
  g[hand_change] = 2
  g[foot_any] = 3
  return g


def pooled(d: dict) -> dict:
  """Both draws of every start as rollouts: r = G / batch median, worth c = <g, g'> / G
  in the same units, and the start index each came from."""
  n = len(d["G1"])
  r = np.concatenate([d["G1"], d["G2"]]) / np.concatenate([d["med"], d["med"]])
  c = np.concatenate([d["dot"] / d["G1"], d["dot"] / d["G2"]]) / np.concatenate([d["med"], d["med"]])
  start = np.concatenate([np.arange(n), np.arange(n)])
  return {"r": r, "c": c, "start": start}


def boot_ci(stat, n_starts: int, start: np.ndarray, reps: int, rng) -> tuple[float, float]:
  """95% interval of ``stat(mask_weights)`` resampling starts (both draws of a start together)."""
  vals = []
  for _ in range(reps):
    pick = np.bincount(rng.integers(0, n_starts, n_starts), minlength=n_starts)
    vals.append(stat(pick[start].astype(float)))
  lo, hi = np.nanquantile(vals, [0.025, 0.975])
  return float(lo), float(hi)


def band_table(p: dict, n_starts: int, reps: int, rng) -> list[dict]:
  r, c, start = p["r"], p["c"], p["start"]
  b = band_of(r)
  rows = []
  for i, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:], strict=True)):
    m = b == i
    if not m.any():
      rows.append({"band": f"{lo:g}-{hi:g}", "rollouts": 0})
      continue

    def worth(w, m=m):
      return np.sum(w * m * c) / np.sum(w * m)

    rows.append({
      "band": f"{lo:g}-{hi:g}", "rollouts": int(m.sum()), "share_rollouts": float(m.mean()),
      "share_sum_G": float(r[m].sum() / r.sum()), "share_sum_G2": float((r[m] ** 2).sum() / (r**2).sum()),
      "mean_G": float(r[m].mean()), "worth": float(c[m].mean()),
      "worth_ci": boot_ci(worth, n_starts, start, reps, rng), "worth_over_G": float((c[m] / r[m]).mean()),
    })  # fmt: skip
  return rows


def cap_table(p: dict, n_starts: int, reps: int, rng) -> list[dict]:
  r, c, start = p["r"], p["c"], p["start"]
  rows = []
  for k in CAPS:
    w = np.minimum(1.0, k / r)

    def removed(s, w=w):
      return 1.0 - np.sum(s * w * c) / np.sum(s * c)

    m = w * r
    rows.append({
      "k": k, "capped": float((r > k).mean()), "norm_removed": float(1.0 - m.sum() / r.sum()),
      "worth_removed": float(removed(np.ones_like(r))), "worth_removed_ci": boot_ci(removed, n_starts, start, reps, rng),
      "noise_energy": float((m**2).mean()), "ess_fraction": float(m.sum() ** 2 / (len(m) * (m**2).sum())),
    })  # fmt: skip
  return rows


def group_table(d: dict, p: dict) -> list[dict]:
  n = len(d["G1"])
  grp = np.concatenate([d["group"], d["group"]])
  r, c = p["r"], p["c"]
  rows = []
  for gi, name in enumerate(GROUPS):
    m = grp == gi
    if not m.any():
      continue
    rows.append({
      "group": name, "starts": int(m.sum() // 2), "share": float(m.sum() / (2 * n)),
      "median_G": float(np.median(r[m])), "p90_G": float(np.quantile(r[m], 0.9)), "p99_G": float(np.quantile(r[m], 0.99)),
      "above_3": float((r[m] > 3).mean()), "above_10": float((r[m] > 10).mean()), "above_30": float((r[m] > 30).mean()),
      "share_sum_G": float(r[m].sum() / r.sum()), "worth_over_G": float(np.mean(c[m] / r[m])),
    })  # fmt: skip
  return rows


def band_groups(d: dict, p: dict) -> list[dict]:
  grp = np.concatenate([d["group"], d["group"]])
  b = band_of(p["r"])
  rows = []
  for i, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:], strict=True)):
    m = b == i
    if m.any():
      rows.append({"band": f"{lo:g}-{hi:g}", **{g: float((grp[m] == gi).mean()) for gi, g in enumerate(GROUPS)}})
  return rows


def spearman(a: np.ndarray, b: np.ndarray) -> float:
  ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
  return float(np.corrcoef(ra, rb)[0, 1])


def value_table(d: dict, quantiles: int = 32) -> dict:
  """The critic's value at the start against log G: a table of mean G per quantile of
  V (their start draw's predictor) and the share of var(log G) it explains."""
  v, G = d["value"], d["G1"] / d["med"]
  edges = np.quantile(v, np.linspace(0, 1, quantiles + 1))
  q = np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, quantiles - 1)
  lg = np.log(G)
  fit = np.array([lg[q == i].mean() for i in range(quantiles)])
  explained = 1.0 - np.var(lg - fit[q]) / np.var(lg)
  return {
    "spearman_value_logG": spearman(v, lg), "logG_var_explained": float(explained),
    "mean_G_per_quantile": [float(G[q == i].mean()) for i in range(quantiles)],
  }  # fmt: skip


def step_variance(d: dict) -> float:
  """Share of the variance of log |g_{b,t}| that lies between rollouts."""
  x = np.log(np.maximum(d["step_norm"], 1e-30))
  return float(np.var(x.mean(1)) / np.var(x))


def summarize(d: dict, reps: int, seed: int) -> dict:
  rng = np.random.default_rng(seed)
  p = pooled(d)
  n = len(d["G1"])
  return {
    "starts": n, "rollouts": 2 * n, "median_G_raw": float(np.median(d["med"])),
    "redraw_rank_corr": spearman(d["G1"], d["G2"]),
    "bands": band_table(p, n, reps, rng), "caps": cap_table(p, n, reps, rng),
    "groups": group_table(d, p), "band_groups": band_groups(d, p), "value": value_table(d),
    "between_rollout_var_share": step_variance(d),
    "return_mean": float(np.mean(d["ret1"])),
  }  # fmt: skip


def report(summ: dict, cfg: dict) -> str:
  def f(x, n=2):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{n}f}"

  sampler = (
    f"reset sampler from `{cfg['sampler_state']}`" if cfg["sampler_state"]
    else f"fresh reset sampler warmed {cfg['args']['sampler_warmup']} steps on this policy"
  )  # fmt: skip
  L = ["# Per-rollout WM gradient tail", "", f"Checkpoint `{cfg['ckpt']}`, {sampler}.", ""]
  L += [
    "Rollouts are imagined from replay starts with the training objective (closed loop, "
    "critic bootstrap). G is the norm of a rollout's action gradient in units of its batch "
    "median. Worth is the projection of a second rollout from the same start, under fresh "
    "sensor noise, onto the first one's direction (Dang & Edelkamp 2026, Eq. 3).",
    "",
  ]
  for h, s in summ.items():
    L += [f"## H = {h} ({s['starts']} starts x 2 draws, batch median over {cfg['batches'][str(h)]} starts)", ""]
    if s["redraw_rank_corr"] > 0.9999:
      L += [
        "**The two draws are identical: imagination adds no sensor noise here (the actor reads "
        "`rep_state`), so the worth equals G and says nothing about the gradient.**",
        "",
      ]
    L += [
      f"- Median G (raw): {s['median_G_raw']:.4g}. Rank correlation of G between the two draws: {s['redraw_rank_corr']:.3f}.",
      f"- Share of var(log |g_bt|) between rollouts: {s['between_rollout_var_share']:.2f}.",
      f"- Critic value at the start vs log G: Spearman {s['value']['spearman_value_logG']:.2f}; "
      f"32 quantiles of V explain {100 * s['value']['logG_var_explained']:.0f}% of var(log G).",
      "",
      "| G / median | rollouts | share | sum G | sum G^2 | mean G | worth [95%] | worth / G |",
      "|---|---|---|---|---|---|---|---|",
    ]
    for b in s["bands"]:
      if not b["rollouts"]:
        continue
      lo, hi = b["worth_ci"]
      L.append(
        f"| {b['band']} | {b['rollouts']} | {100 * b['share_rollouts']:.2f}% | {100 * b['share_sum_G']:.1f}% | "
        f"{100 * b['share_sum_G2']:.1f}% | {f(b['mean_G'])} | {f(b['worth'])} [{f(lo)}, {f(hi)}] | {f(b['worth_over_G'])} |"
      )
    L += ["", "| cap k | capped | sum G removed | worth removed [95%] | noise energy | ESS / B |", "|---|---|---|---|---|---|"]
    for c in s["caps"]:
      lo, hi = c["worth_removed_ci"]
      L.append(
        f"| {c['k']} | {100 * c['capped']:.2f}% | {100 * c['norm_removed']:.1f}% | "
        f"{100 * c['worth_removed']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] | {f(c['noise_energy'], 1)} | {f(c['ess_fraction'])} |"
      )
    L += [
      "",
      "| reference contact | starts | share | median G | p90 | p99 | > 3x | > 10x | > 30x | sum G | worth / G |",
      "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in s["groups"]:
      L.append(
        f"| {g['group']} | {g['starts']} | {100 * g['share']:.1f}% | {f(g['median_G'])} | {f(g['p90_G'])} | {f(g['p99_G'])} | "
        f"{100 * g['above_3']:.1f}% | {100 * g['above_10']:.2f}% | {100 * g['above_30']:.2f}% | {100 * g['share_sum_G']:.1f}% | "
        f"{f(g['worth_over_G'])} |"
      )
    L += ["", "| G / median | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for b in s["band_groups"]:
      L.append(f"| {b['band']} | " + " | ".join(f"{100 * b[g]:.0f}%" for g in GROUPS) + " |")
    L.append("")
  return "\n".join(L)


# ------------------------------------------------------------------ imagination


def build_runner(args, device):
  import wandb
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401
  from supermimic.hoi.env_cfg import configure_hoi_env, configure_hoi_physics
  from supermimic.runners.run_config import load_runner_cfg
  from supermimic.runners.supermimic_runner import SuperMimicRunner
  from supermimic.scripts.train_utils import create_env

  cfg = load_runner_cfg(wandb.Api().run(args.wandb_run).config)
  cfg.eval_motion_file = None
  cfg.init_from = None
  env_cfg = load_env_cfg("SuperMimic-HOI-G1", play=False)
  configure_hoi_env(env_cfg, args.train_lib)
  configure_hoi_physics(env_cfg, cfg.hoi_physics, push=cfg.hoi_push, action_contract=cfg.hoi_action_contract)
  env_cfg.commands["motion"].sampling_mode = "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
  env = create_env(env_cfg, args.num_envs, device)
  runner = SuperMimicRunner(env=env, cfg=cfg, task_id="SuperMimic-HOI-G1", device=device)
  ckpt = Path(args.ckpt)

  def load(name: str):
    return torch.load(ckpt / name, map_location=device, weights_only=False)

  learner = runner.policy_learner
  runner._wm.load_bundle(load("world_model.pt"))
  learner.actor.load_state_dict(load("actor.pt"))
  learner.critic.load_state_dict(load("critic.pt"))
  return runner


def refill(runner, sampler_state: str | None, warmup: int, device) -> float:
  """Fill the replay buffer with the checkpoint's policy; the normalizers stay the
  checkpoint's. The reset sampler loads ``sampler_state``, or without one starts
  fresh and is warmed for ``warmup`` steps on this policy's own returns first. The
  buffer is a ring, so it keeps only the steps collected after the warm-up."""
  runner._stop_requested = False
  runner._flush_normalization = runner._pending_norm_updates.clear
  sampler = runner._sampler
  if sampler_state and sampler is not None:
    state = torch.load(sampler_state, map_location=device, weights_only=False)
    sampler.load_state_dict(state["sampler"])
    runner.motion_cmd.set_sampling_distribution(sampler._distribution())
    del state
    warmup = 0
  t0 = time.time()
  runner.env.reset()
  runner._seed_sim_history()
  for i in range(warmup + runner.cfg.buffer_size):
    runner.step()
    if sampler is not None and i + 1 == warmup:
      print(f"[sampler] warmed {warmup} steps: {100 * (sampler.count > 0).float().mean():.1f}% of "
            f"{sampler.count.numel()} bins measured", flush=True)  # fmt: skip
  return time.time() - t0


def rollout_gradients(learner, start, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
  """J_b of ``_imagine`` + ``_bootstrap`` at ``horizon`` and its action gradients
  ``(b, horizon, A)``, through the policy's later actions."""
  wm_env, actor, cfg = learner.wm_env, learner.actor, learner.cfg
  obs = wm_env.reset(start)
  zs, ret, survival, p = [], 0.0, 1.0, None
  for t in range(horizon):
    action = actor(obs)
    z = torch.zeros_like(action, requires_grad=True)
    obs, reward, p = wm_env.step(action + z)
    ret = ret + cfg.gamma**t * survival * reward
    if cfg.survival_masking:
      survival = survival * (1 - p)
    zs.append(z)
  value = learner.critic(obs["critic"]).clamp(max=learner._v_max).squeeze(-1)
  alive = survival if cfg.survival_masking else 1.0 - p
  ret = ret + cfg.gamma**horizon * value * alive
  grads = torch.autograd.grad(ret.sum(), zs)
  return ret.detach(), torch.stack(grads, dim=1)


def contacts(lib, ends: torch.Tensor, m: torch.Tensor, horizon: int) -> dict[str, torch.Tensor]:
  """Reference contacts over the rollout's frames m .. m+H, held at the clip's last
  frame as the WM env holds it."""
  end = ends[torch.searchsorted(ends, m, right=True).clamp(max=ends.numel() - 1)]
  f = torch.minimum(m[:, None] + torch.arange(horizon + 1, device=m.device), end[:, None] - 1)
  hand = (lib.hand_contact[f] == 1).flatten(2)  # (b, H+1, 2)
  foot = (lib.foot_contact[f] == 1).flatten(2)
  return {
    "hand_any": hand.any(dim=(1, 2)), "hand_change": (hand[:, 1:] != hand[:, :-1]).any(dim=(1, 2)),
    "foot_any": foot.any(dim=(1, 2)), "type": lib.variant_type[lib.frame_variant[m]],
  }  # fmt: skip


def measure(runner, horizon: int, starts: int, batch: int, chunk: int) -> dict[str, np.ndarray]:
  learner = runner.policy_learner
  wm_env = learner.wm_env
  learner.actor.train()  # as update() runs it
  for module in (wm_env.dynamics, wm_env.representation, learner.critic):
    module.eval()
    module.requires_grad_(False)
  lib, ends = runner.motion_cmd.lib, wm_env.motion.motion_ends
  out: dict[str, list] = {k: [] for k in ("G1", "G2", "dot", "med", "ret1", "value", "m", "step_norm", "type")}
  out |= {"hand_any": [], "hand_change": [], "foot_any": []}
  done = 0
  while done < starts:
    pool = wm_env.sample_initial_states()  # one training batch of starts
    for lo in range(0, pool.shape[0] - batch + 1, batch):
      sub = pool[lo : lo + batch]
      G1, G2, dot, ret1, step_norm = [], [], [], [], []
      for c in range(0, batch, chunk):
        st = sub[c : c + chunk]
        r1, g1 = rollout_gradients(learner, st, horizon)
        _, g2 = rollout_gradients(learner, st, horizon)
        G1.append(g1.flatten(1).norm(dim=1))
        G2.append(g2.flatten(1).norm(dim=1))
        dot.append((g1 * g2).sum(dim=(1, 2)))
        ret1.append(r1)
        step_norm.append(g1.norm(dim=-1))
        del g1, g2
      G1 = torch.cat(G1)
      with torch.no_grad():
        value = learner.critic(wm_env.reset(sub)["critic"]).squeeze(-1)
      ct = contacts(lib, ends, sub["motion_time"], horizon)
      rec = {"G1": G1, "G2": torch.cat(G2), "dot": torch.cat(dot), "ret1": torch.cat(ret1),
             "med": G1.median().expand(batch), "value": value, "m": sub["motion_time"],
             "step_norm": torch.cat(step_norm), **ct}  # fmt: skip
      for k, v in rec.items():
        out[k].append(v.detach().float().cpu() if v.dtype.is_floating_point else v.cpu())
      done += batch
      if done >= starts:
        break
    print(f"[H={horizon}] {done}/{starts} starts", flush=True)
  arrays = {k: torch.cat(v).numpy() for k, v in out.items()}
  arrays["group"] = contact_group(arrays["hand_any"], arrays["hand_change"], arrays["foot_any"])
  return arrays


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  for a in ("--wandb-run", "--train-lib", "--ckpt", "--out"):
    ap.add_argument(a, required=True)
  ap.add_argument("--sampler-state", default=None, help="a trainer_state.pt whose reset sampler to use")
  ap.add_argument("--sampler-warmup", type=int, default=2000,
                  help="without --sampler-state: env steps that warm a fresh reset sampler on this policy first")
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--horizons", default="32,64")
  ap.add_argument("--batches", default="32:4096,64:1024", help="H:B, starts per batch median (the paper's B per H)")
  ap.add_argument("--starts", type=int, default=32768, help="starts per horizon; each is imagined twice")
  ap.add_argument("--imagined-steps", type=int, default=32768, help="rollouts x H per backward pass")
  ap.add_argument("--bootstrap", type=int, default=200)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  device = "cuda:0"
  torch.manual_seed(args.seed)
  horizons = [int(h) for h in args.horizons.split(",")]
  batches = {int(k): int(v) for k, v in (x.split(":") for x in args.batches.split(","))}
  t0 = time.time()
  runner = build_runner(args, device)
  pcfg = runner.policy_learner.cfg
  print(f"[policy cfg] {pcfg}", flush=True)
  fill_s = refill(runner, args.sampler_state, args.sampler_warmup, device)
  print(f"[refill] {runner.replay_buffer.num_transitions} steps x {args.num_envs} envs in {fill_s:.0f} s", flush=True)
  cfg = {"args": vars(args), "batches": {str(h): batches[h] for h in horizons}, "ckpt": args.ckpt,
         "sampler_state": args.sampler_state, "policy_cfg": {k: getattr(pcfg, k) for k in vars(pcfg)},
         "bands": list(BANDS), "caps": list(CAPS), "groups": list(GROUPS)}  # fmt: skip
  summ = {}
  for h in horizons:
    t_h = time.time()
    b = batches[h]
    if runner.policy_learner.wm_env.num_envs % b:
      raise ValueError(f"batch {b} must divide the sampled pool {runner.policy_learner.wm_env.num_envs}")
    chunk = min(b, max(1, args.imagined_steps // h))
    d = measure(runner, h, args.starts, b, chunk)
    np.savez(out / f"tail_h{h}.npz", **d)
    summ[str(h)] = summarize(d, args.bootstrap, args.seed + h)
    print(f"[H={h}] {time.time() - t_h:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
  (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
  text = report(summ, cfg)
  (out / "report.md").write_text(text)
  print(text, flush=True)
  print(f"[done] {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
  main()
