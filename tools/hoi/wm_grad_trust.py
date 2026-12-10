"""How much of a rollout's WM gradient the simulator confirms, by band of its norm.

The simulator test of Dang & Edelkamp (2026, "Trust what repeats", Sec. IV-C, Table I),
closed loop, on the HOI teacher:

1. Start states are the simulator snapshots a ``wm_grad_check.py`` run kept
   (``--windows``: its ``windows_state.pt``, ``windows.csv``, ``checks.json``).
2. From each start the world model imagines ``--horizon`` steps with the training
   objective: the policy in the loop, survival masking and the critic's bootstrap
   (``BpttPolicyLearner._imagine`` + ``ActorCriticPolicyLearner._bootstrap``). Its action
   gradient ``g_t = dJ / da_t`` is the total derivative (through the policy's later
   actions), and ``G = |g|``.
3. The simulator is restored to the same snapshot and plays the same policy closed loop
   with its actions at every step shifted by ``+- delta``, ``delta = eps g / G`` with
   ``eps`` set so the largest element of ``delta`` is ``--deltas`` (raw action units).
   With ``--perturb-steps N`` only the first ``N`` steps are shifted: ``g`` is cut to
   those steps (``g_p``, norm ``G_p``) before it is scaled, and later steps play the policy
   unchanged. ``N = 1`` tests the step-0 action gradient alone, ``dQ/da`` of the WM's
   ``Q(s, a) = sum_k gamma^k r_k + gamma^H V(s_H)`` with the policy acting after ``a``.
   Its objective is the same one on the simulated states: the WM's reward functions,
   soft-termination survival and the critic at the last state.
4. ``trust = (J_sim(+delta) - J_sim(-delta)) / (2 eps G_p)``: 1 means the simulator moves as
   much as the gradient predicts. Also the WM's own finite difference along ``delta``,
   whether the two agree in sign, and two unperturbed replays as the noise floor.

Bands are ``G`` (the whole rollout's gradient norm, so the windows fall in the same bands
whatever ``--perturb-steps``) over ``--train-median``, the batch median of G over training
starts at this horizon (``wm_grad_tail.py``), and also over the windows' own median
weighted back to the recording's mix of cells; with ``--perturb-steps`` also ``G_p`` over
its weighted window median.

  python tools/hoi/wm_grad_trust.py --wandb-run E/P/ID --train-lib LIB --lib FULL_LIB \\
      --ckpt CKPT_DIR --windows WMGRAD_RUN_DIR --out DIR [--limit 256]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_grad_bands as WB  # noqa: E402
import wm_grad_check as WC  # noqa: E402

BANDS = (0.0, 1.0, 3.0, 5.0, 10.0, 30.0, math.inf)


def scale_delta(g: torch.Tensor, delta_max: float) -> tuple[torch.Tensor, torch.Tensor]:
  """``delta = eps g / G`` with ``max |delta| = delta_max`` per row of ``g`` ``(B, L, A)``;
  returns ``delta`` and ``eps`` ``(B,)``. The WM predicts ``J(+d) - J(-d) = 2 eps G``."""
  G = g.flatten(1).norm(dim=1).clamp(min=1e-30)
  unit = g / G[:, None, None]
  eps = delta_max / unit.flatten(1).abs().amax(dim=1).clamp(min=1e-30)
  return unit * eps[:, None, None], eps


def leading_steps(g: torch.Tensor, n: int) -> torch.Tensor:
  """``g`` ``(B, L, A)`` with the steps from ``n`` on set to zero; ``n <= 0`` keeps them all."""
  if n <= 0:
    return g
  out = torch.zeros_like(g)
  out[:, :n] = g[:, :n]
  return out


def clamp_frames(ends: torch.Tensor, m0: torch.Tensor, t: int) -> torch.Tensor:
  """Frame ``m0 + t`` held at its clip's last frame, as the WM env holds it."""
  end = ends[torch.searchsorted(ends, m0, right=True).clamp(max=ends.numel() - 1)]
  return torch.minimum(m0 + t, end - 1)


class Objective:
  """The training objective of a rollout, in the world model and on simulated states."""

  def __init__(self, ev, wm, scorer, actor, critic, v_max: float, gamma: float, survival: bool):
    self.ev, self.wm, self.scorer = ev, wm, scorer
    self.actor, self.critic, self.v_max = actor, critic, v_max
    self.gamma, self.survival = gamma, survival

  def policy(self, full, ctx, m) -> torch.Tensor:
    """The actor's action at simulated full states, as the training collection builds its input."""
    from supermimic.tasks.task_spec import build_actor_obs_td

    rep = self.ev.rep
    rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
    sensor = rep.compute_actor_sensor(rep_state, ctx, aux_state=aux, sim_actor_obs=None, noisy=False)
    goal = self.ev.task.extract_training_goal(self.ev.cmd.motion, m, aux)
    cols = rep.context_columns
    td = build_actor_obs_td({"motion": goal}, sensor.unsqueeze(1), context=None if cols is None else ctx[:, cols])
    return self.actor(td)

  def value(self, full, ctx, m) -> torch.Tensor:
    rep = self.ev.rep
    rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
    goal, _ = rep.compute_wm_goal(self.ev.cmd.motion, m, aux)
    return self.critic(torch.cat([rep_state, goal, ctx], dim=-1)).clamp(max=self.v_max).squeeze(-1)

  def imagine(self, start, horizon: int, offsets=None, grad: bool = False):
    """``J`` ``(B,)`` of a closed-loop WM rollout; with ``grad`` also ``dJ/da_t`` ``(B, L, A)``;
    and the first action (for the start-state check)."""
    from tensordict import TensorDict

    b = start["full"].shape[0]
    td = TensorDict({"state": start["full"], "prev_action": start["prev_action"], "prev_cmd": start["prev_cmd"],
                     "sim_ctx": start["sim_ctx"], "motion_time": start["m"]}, batch_size=[b])  # fmt: skip
    with torch.set_grad_enabled(grad):
      obs = self.wm.reset(td)
      zs, ret, alive, p, first = [], 0.0, 1.0, None, None
      for t in range(horizon):
        a = self.actor(obs)
        if first is None:
          first = a.detach()
        if grad:
          z = torch.zeros_like(a, requires_grad=True)
          zs.append(z)
          a = a + z
        if offsets is not None:
          a = a + offsets[:, t]
        obs, r, p = self.wm.step(a)
        ret = ret + self.gamma**t * alive * r
        if self.survival:
          alive = alive * (1 - p)
      v = self.critic(obs["critic"]).clamp(max=self.v_max).squeeze(-1)
      ret = ret + self.gamma**horizon * v * (alive if self.survival else 1 - p)
      g = torch.stack(torch.autograd.grad(ret.sum(), zs), dim=1) if grad else None
    return ret.detach(), g, first

  def simulated(self, full_next, actions, prev_action, ctx, m0, ends) -> torch.Tensor:
    """``J`` ``(B,)`` of simulated post-step states ``(B, L, D)`` reached by ``actions``."""
    L = actions.shape[1]
    terms, p = self.scorer.sim(full_next, actions, prev_action, m0)
    ret = self.scorer.returns(terms, p)[:, -1].sum(-1)
    alive = torch.prod(1 - p, dim=1) if self.survival else 1 - p[:, -1]
    v = self.value(full_next[:, -1], ctx, clamp_frames(ends, m0, L))
    return ret + self.gamma**L * v * alive


class ClosedBrancher(WC.Brancher):
  """Plays the policy closed loop from window snapshots, with action offsets."""

  def __init__(self, ev, win, scorer, objective: Objective):
    super().__init__(ev, win, scorer)
    self.obj = objective
    self.ctx_err_by_spec: dict[str, float] = {}
    self.ctx_example: dict | None = None

  def check_context(self, ids: torch.Tensor, ctx: torch.Tensor) -> float:
    """Largest difference, per sim-context spec, between the restored worlds' context and
    the snapshots'; keeps the raw values of the first mismatch seen."""
    sc = self.ev.runner._sim_context
    now = sc.read(self.raw)[ids]
    diff = (now - ctx).abs()
    for spec in sc.specs:
      cols = sc.find(spec.name)
      e = float(diff[:, cols].max())
      self.ctx_err_by_spec[spec.name] = max(self.ctx_err_by_spec.get(spec.name, 0.0), e)
      if e > 1e-4 and self.ctx_example is None:
        row = int(diff[:, cols].amax(-1).argmax())
        self.ctx_example = {
          "spec": spec.name, "world": int(ids[row]),
          "snapshot_raw": sc.denormalize(ctx[row], cols).tolist(), "restored_raw": sc.denormalize(now[row], cols).tolist(),
        }  # fmt: skip
        print(f"[ctx] first mismatch: {self.ctx_example}", flush=True)
    return float(diff.max())

  @torch.no_grad()
  def run_closed(self, w: torch.Tensor, offsets: torch.Tensor) -> dict:
    """Windows ``w`` ``(S,)`` played for ``L`` steps with ``offsets`` ``(S, L, A)`` added to
    the policy's actions. Returns ``J`` ``(S,)``, ``valid`` and the first action ``(S, A)``."""
    ev, win, raw, obj = self.ev, self.win, self.raw, self.obj
    S, L, A = offsets.shape
    J = torch.zeros(S, device=raw.device)
    valid_out = torch.zeros(S, dtype=torch.bool, device=raw.device)
    first_out = torch.zeros((S, A), device=raw.device)
    ctx_err = 0.0
    var = win["variant"][w]
    queues = [torch.nonzero(var == v).squeeze(-1) for v in range(self.nvar)]
    ptr = [0] * self.nvar
    act = torch.zeros((raw.num_envs, A), device=raw.device)
    ends = ev.cmd.motion.motion_ends
    while True:
      seqs, ids = [], []
      for v in range(self.nvar):
        k = min(len(queues[v]) - ptr[v], len(self.worlds[v]))
        if k > 0:
          seqs.append(queues[v][ptr[v] : ptr[v] + k])
          ids.append(self.worlds[v][:k])
          ptr[v] += k
      if not seqs:
        break
      seqs, ids = torch.cat(seqs), torch.cat(ids)
      ws = w[seqs]
      self.restore(ids, ws)
      ctx, m0, prev = win["sim_ctx"][ws], win["m"][ws], win["prev_action"][ws]
      ctx_err = max(ctx_err, self.check_context(ids, ctx))
      full = win["full"][ws]
      B = len(seqs)
      full_next = torch.empty((B, L, full.shape[-1]), device=raw.device)
      actions = torch.empty((B, L, A), device=raw.device)
      valid = torch.ones(B, dtype=torch.bool, device=raw.device)
      for t in range(L):
        a = obj.policy(full, ctx, clamp_frames(ends, m0, t))
        if t == 0:
          first_out[seqs] = a
        a = a + offsets[seqs, t]
        act.zero_()
        act[ids] = a
        o, _, dones, _ = ev.env.step(act)
        self.env_steps += 1
        valid &= ev.finite(dones)[ids]
        full = o["full_state"][ids]
        full_next[:, t] = full
        actions[:, t] = a
      Jb = obj.simulated(full_next, actions, prev, ctx, m0, ends)
      J[seqs] = Jb
      valid_out[seqs] = valid & torch.isfinite(Jb)
    return {"J": J, "valid": valid_out, "first": first_out, "ctx_err": ctx_err}


# ------------------------------------------------------------------ report


def report(d: dict, windows: list[dict], cells: dict, cfg: dict) -> tuple[str, dict]:
  H, deltas, n = cfg["horizon"], cfg["deltas"], cfg["perturb_steps"]
  rng = np.random.default_rng(cfg["seed"])
  on = np.array([w["on_track"] == "True" for w in windows])[d["window"]]
  wts = WB.cell_weights(windows, cells, 32)[d["window"]]
  cls = np.array([w[f"class_h{H}"] for w in windows])[d["window"]]
  hchg = np.array([w[f"hand_change_h{H}"] == "True" for w in windows])[d["window"]]
  G, Gp = d["G"], d["Gp"]
  part = Gp / np.maximum(G, 1e-30)
  ok_base = on & d["valid0"].all(1) & np.isfinite(G) & (G > 0) & (Gp > 0)
  med_w = WB.weighted_median(G[ok_base], wts[ok_base])
  med_wp = WB.weighted_median(Gp[ok_base], wts[ok_base])
  summary = {"windows": int(ok_base.sum()), "perturb_steps": n, "train_median": cfg["train_median"],
             "window_median": med_w, "window_median_perturbed": med_wp,
             "perturbed_part_median": float(np.median(part[ok_base]))}  # fmt: skip
  rel = np.abs(d["J_wm0"] - d["J_sim0"][:, 0]) / np.maximum(np.abs(d["J_sim0"][:, 0]), 1e-9)
  summary["wm_vs_sim_unperturbed_rel_median"] = float(np.median(rel[ok_base]))
  summary["first_action_max_diff"] = float(d["first_diff"].max())
  steps = "every step" if n <= 0 else f"only the first {n} step{'s' if n > 1 else ''} (later steps play the policy)"
  L = [f"# Closed-loop simulator trust of the WM gradient, by band: `{Path(cfg['out']).name}`", ""]
  L += [
    f"Checkpoint `{cfg['ckpt']}`; starts: {summary['windows']} on-track snapshots of `{cfg['windows']}`; H = {H}, "
    f"the training objective (closed loop, survival masking, critic bootstrap). Actions shifted at {steps}.",
    "",
    f"- Unperturbed J, WM vs simulator: median relative gap {100 * summary['wm_vs_sim_unperturbed_rel_median']:.1f}%.",
    f"- First action, WM start vs restored simulator: max abs difference {summary['first_action_max_diff']:.2e}.",
    f"- Sim context of the restored worlds vs the snapshots: max abs difference {cfg['ctx_err']:.2e}; "
    f"per spec {cfg['ctx_err_by_spec']}; first mismatch {cfg['ctx_example']}.",
    f"- Median G: training starts {cfg['train_median']:.4g}; these windows (weighted) {med_w:.4g}.",
    f"- Perturbed part of the gradient, G_p / G: median {summary['perturbed_part_median']:.3f}; "
    f"median G_p (weighted) {med_wp:.4g}.",
    "",
  ]
  norms = [("training median", "G / training median", G, cfg["train_median"]),
           ("window median", "G / window median", G, med_w)]  # fmt: skip
  if n > 0:
    norms.append(("perturbed window median", "G_p / its window median", Gp, med_wp))
  for norm_name, title, val, med in norms:
    r = val / med
    b = np.searchsorted(np.asarray(BANDS[1:-1]), r, side="right")
    L += [f"## Bands of {title}", ""]
    for di, dm in enumerate(deltas):
      pred = 2 * d["eps"][:, di] * Gp
      ds = d["J_sim"][:, di, 0] - d["J_sim"][:, di, 1]
      dw = d["J_wm"][:, di, 0] - d["J_wm"][:, di, 1]
      noise = np.abs(d["J_sim0"][:, 0] - d["J_sim0"][:, 1])
      ok = ok_base & d["valid"][:, di].all(1)
      trust, fd = ds / pred, dw / pred
      L += [
        f"### max |delta| = {dm}",
        "",
        "| G / median | windows | share (weighted) | trust (sim), median | trust, sum ratio [95%] | WM finite diff | "
        "sign agrees | confirmed slope (trust x G/med) | replica gap / predicted | G_p / G | hand_object | "
        "of which contact changes | foot_object |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
      ]
      rows = []
      for i, (lo, hi) in enumerate(zip(BANDS[:-1], BANDS[1:], strict=True)):
        m = ok & (b == i)
        if not m.any():
          continue
        ho = m & (cls == "hand_object")

        def pc(x, m=m):
          return 100 * wts[x].sum() / wts[m].sum()

        sel = np.nonzero(m)[0]
        boots = [ds[s].sum() / pred[s].sum() for s in (rng.choice(sel, len(sel)) for _ in range(500))]
        row = {
          "band": f"{lo:g}-{hi:g}", "windows": int(m.sum()), "share": float(wts[m].sum() / wts[ok].sum()),
          "trust": float(np.median(trust[m])), "trust_sum": float(ds[m].sum() / pred[m].sum()),
          "trust_sum_ci": [float(x) for x in np.quantile(boots, [0.025, 0.975])], "fd": float(np.median(fd[m])),
          "sign": float(np.mean(np.sign(ds[m]) == np.sign(pred[m]))), "slope": float(np.median(trust[m] * r[m])),
          "noise": float(np.median(noise[m] / pred[m])), "part": float(np.median(part[m])),
        }  # fmt: skip
        rows.append(row)
        lo_ci, hi_ci = row["trust_sum_ci"]
        L.append(
          f"| {row['band']} | {row['windows']} | {100 * row['share']:.1f}% | {row['trust']:.2f} | "
          f"{row['trust_sum']:.2f} [{lo_ci:.2f}, {hi_ci:.2f}] | {row['fd']:.2f} | "
          f"{100 * row['sign']:.0f}% | {row['slope']:.2f} | {row['noise']:.2f} | {row['part']:.2f} | {pc(ho):.0f}% | "
          f"{100 * hchg[ho].mean() if ho.any() else float('nan'):.0f}% | {pc(m & (cls == 'foot_object')):.0f}% |"
        )
      summary[f"{norm_name}/delta{dm}"] = rows
      L.append("")
  return "\n".join(L), summary


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  for a in ("--wandb-run", "--train-lib", "--lib", "--ckpt", "--windows", "--out"):
    ap.add_argument(a, required=True)
  ap.add_argument("--horizon", type=int, default=32)
  ap.add_argument("--deltas", default="0.05,0.01", help="largest element of the perturbation, raw action units")
  ap.add_argument("--perturb-steps", type=int, default=0, help="shift only the first N steps' actions (0 = all)")
  ap.add_argument("--train-median", type=float, default=0.3483, help="batch median of G over training starts")
  ap.add_argument("--chunk", type=int, default=512, help="windows per WM gradient pass")
  ap.add_argument("--limit", type=int, default=0, help="only the first N on-track windows (pilot)")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  out, src = Path(args.out), Path(args.windows)
  out.mkdir(parents=True, exist_ok=True)
  device = "cuda:0"
  torch.manual_seed(args.seed)
  t0 = time.time()
  deltas = [float(x) for x in args.deltas.split(",")]
  H = args.horizon
  if H > 32:
    raise ValueError("the windows were recorded valid for 32 steps")
  if args.perturb_steps > H:
    raise ValueError("--perturb-steps is longer than the horizon")

  from supermimic.envs.world_model_env import WorldModelEnv
  from supermimic.hoi import evaluate

  runner = WC.build_runner(args, device)
  learner = runner.policy_learner
  learner.critic.load_state_dict(torch.load(Path(args.ckpt) / "critic.pt", map_location=device, weights_only=False))
  base_cfg = evaluate.hoi_eval_env_cfg

  def eval_cfg_with_sensors(library, *a, **k):
    cfg = base_cfg(library, *a, **k)
    cfg.scene.sensors = (*cfg.scene.sensors, *WC.contact_sensors())
    return cfg

  evaluate.hoi_eval_env_cfg = eval_cfg_with_sensors
  ev = WC.make_recorder(evaluate.HoiEvaluator)(runner, args.lib)
  dyn = runner._dynamics
  for module in (dyn, ev.rep, learner.critic, learner.actor):
    module.eval()
    module.requires_grad_(False)
  pcfg = runner.cfg.policy
  gamma, survival = float(pcfg.gamma), bool(pcfg.survival_masking)
  wm = WorldModelEnv(
    dynamics=dyn, representation=ev.rep, env=runner.env, batch_size=1, replay_buffer=None,
    task_specs=[ev.task], history_length=runner.cfg.history_length,
    termination_softness=runner.cfg.termination_softness, device=device,
  )  # fmt: skip
  wm.motion = ev.cmd.motion  # the replayed library, not the training one
  scorer = WC.Scorer(ev.rep, ev.cmd.motion, wm, gamma, survival)
  obj = Objective(ev, wm, scorer, learner.actor, learner.critic, learner._v_max, gamma, survival)
  print(f"[cfg] gamma {gamma}, survival {survival}, H {H}, actor obs {runner.cfg.actor_obs}, deltas {deltas}, "
        f"perturbed steps {args.perturb_steps or 'all'}", flush=True)  # fmt: skip

  state = torch.load(src / "windows_state.pt", map_location="cpu", weights_only=False)
  win = {k: v.to(device) for k, v in state["win"].items()}
  variant = WC.window_variants(win, ev.cmd.world_variant)
  if "variant" in win and not torch.equal(win["variant"], variant):
    raise RuntimeError("the eval env's object variants differ from the recording's")
  win["variant"] = variant
  with (src / "windows.csv").open() as f:
    windows = list(csv.DictReader(f))
  cells = json.loads((src / "checks.json").read_text())["cells"]
  on_track = np.array([w["on_track"] == "True" for w in windows])
  idx = np.nonzero(on_track)[0]
  if args.limit:
    idx = np.random.default_rng(args.seed).permutation(idx)[: args.limit]
    idx.sort()
  brancher = ClosedBrancher(ev, win, scorer, obj)
  A = ev.env.num_actions
  keys = ("window", "G", "Gp", "eps", "J_wm0", "J_wm", "J_sim", "valid", "J_sim0", "valid0", "first_diff")
  res = {k: [] for k in keys}
  ctx_err = 0.0
  for lo in range(0, len(idx), args.chunk):
    wi = torch.as_tensor(idx[lo : lo + args.chunk], device=device)
    b = len(wi)
    st = {k: win[k][wi] for k in ("full", "prev_action", "prev_cmd", "sim_ctx", "m")}
    J0, g, first_wm = obj.imagine(st, H, grad=True)
    G = g.flatten(1).norm(dim=1)
    gp = leading_steps(g, args.perturb_steps)
    Gp = gp.flatten(1).norm(dim=1)
    offs, eps, Jwm = [torch.zeros_like(g), torch.zeros_like(g)], [], []
    for dm in deltas:
      dl, e = scale_delta(gp, dm)
      eps.append(e)
      Jwm.append(torch.stack([obj.imagine(st, H, offsets=s * dl)[0] for s in (1, -1)], dim=1))
      offs += [dl, -dl]
    S = len(offs)
    flat = torch.stack(offs, dim=1).reshape(b * S, H, A)
    sim = brancher.run_closed(wi.repeat_interleave(S), flat)
    ctx_err = max(ctx_err, sim["ctx_err"])
    Js, vs = sim["J"].view(b, S), sim["valid"].view(b, S)
    first_diff = (sim["first"].view(b, S, A)[:, 0] - first_wm).abs().amax(-1)
    rec = {
      "window": wi, "G": G, "Gp": Gp, "eps": torch.stack(eps, 1), "J_wm0": J0, "J_wm": torch.stack(Jwm, 1),
      "J_sim": Js[:, 2:].reshape(b, len(deltas), 2), "valid": vs[:, 2:].reshape(b, len(deltas), 2),
      "J_sim0": Js[:, :2], "valid0": vs[:, :2], "first_diff": first_diff,
    }  # fmt: skip
    for k, v in rec.items():
      res[k].append(v.detach().cpu())
    by_spec = {k: round(v, 4) for k, v in brancher.ctx_err_by_spec.items() if v > 1e-4}
    print(f"[trust] {min(lo + args.chunk, len(idx))}/{len(idx)} windows, {time.time() - t0:.0f} s, "
          f"first-action diff {float(first_diff.max()):.1e}, ctx diff {ctx_err:.1e} {by_spec}", flush=True)  # fmt: skip
  d = {k: torch.cat(v).numpy() for k, v in res.items()}
  np.savez(out / f"trust_h{H}.npz", **d)
  cfg = {**vars(args), "deltas": deltas, "ctx_err": ctx_err, "ctx_err_by_spec": brancher.ctx_err_by_spec,
         "ctx_example": brancher.ctx_example, "env_steps": brancher.env_steps}  # fmt: skip
  text, summ = report(d, windows, cells, cfg)
  (out / "report.md").write_text(text)
  (out / "summary.json").write_text(json.dumps(summ, indent=1))
  (out / "config.json").write_text(json.dumps(cfg, indent=1))
  print(text, flush=True)
  print(f"[done] {len(idx)} windows, {brancher.env_steps} env steps, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
  main()
