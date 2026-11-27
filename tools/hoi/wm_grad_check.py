"""Do the world model's action gradients improve the simulator's reward? An open-loop
gradient test of a SuperMimic HOI checkpoint, split by what touches what.

1. record    Play every clip of ``--lib`` once with the protected evaluation's settings
             (``supermimic.hoi.evaluate``: EMA actor, nominal physics, seed 42). Every
             ``--stride`` steps keep a full simulator snapshot of every world (qpos,
             qvel, qacc_warmstart, ctrl, the actuators' command-delay buffer, episode
             length, reference frame); keep every step's policy action and contact flags
             (each hand / foot with the object, any robot body with the object, each
             foot with the floor).
2. select    Windows (clip, start step >= ``--warmup``) whose next ``max(--horizons)``
             steps were all simulated. Each window and horizon H is classified by the
             contacts of its H + 1 states (``classify``); up to ``--per-cell`` windows
             are drawn per cell: (contact class, object type) for windows touching the
             object, (free, gait) for the rest.
3. branch    For every window and H: the world model's objective
             ``J_H(a) = sum_t gamma^t S_t r_t``, the BPTT return without the critic
             (the run's reward terms, soft-termination survival ``S_t`` and gamma), and
             its gradient with respect to the H x 29 policy actions, open loop (later
             actions held fixed). The actions are moved by ``alpha`` (per-element RMS, raw
             action units) along RMS-normalised directions: the WM gradient of the total,
             object or body-tracking objective restricted to all joints, the arms or the
             legs (``WM_DIRECTIONS``), and random directions. Each moved sequence is
             replayed open loop in the simulator from the window's snapshot, restored into
             a world that holds the same object, and scored with the same reward
             functions on the simulated states. The action-rate term is scored but kept
             out of the objectives: it does not pass through the dynamics, so its
             gradient is exact in both. ``--replicas`` replays of the policy's own
             actions give the noise floor and check the restore; the minus side at
             ``--fd-alpha`` gives the simulator's directional derivative along each WM
             direction.
4. oracle    (``--oracle-windows``) Antithetic Gaussian probes ``J(a +- sigma u)`` in the
             simulator: their correlation with the WM's ``g . u`` estimates the cosine
             between the WM gradient and the simulator's (smoothed) gradient.
5. optimize  (``--opt-steps``) Normalised gradient ascent on the WM's total objective,
             every iterate scored in the simulator.

Writes into ``--out``: ``config.json``, ``checks.json``, ``windows.csv`` /
``windows.npz`` (one row per window), ``baseline.npz`` (replicas, the recording's own
scores, WM prediction errors), ``h<H>.npz``, ``oracle_h<H>.npz``, ``opt_h<H>.npz``.
``tools/hoi/wm_grad_report.py`` summarises them. ``windows_state.pt`` keeps the chosen
windows' snapshots: with ``--resume`` an interrupted run (e.g. a preempted job, requeued)
continues from it and skips every stage whose file is already written.

  python tools/hoi/wm_grad_check.py --wandb-run E/P/ID --train-lib LIB --lib FULL_LIB \
      --ckpt CKPT_DIR --out DIR
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

TRACK_TERMS = ("root_pos", "root_ori", "body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "action_rate", "joint_limit")
HOI_TERMS = ("object_pos", "object_ori", "object_lin_vel", "object_ang_vel", "hand_object", "contact", "penetration")
TERMS = TRACK_TERMS + HOI_TERMS
OBJECTIVES = {
  "total": tuple(t for t in TERMS if t != "action_rate"),
  "object": HOI_TERMS,
  "body": TRACK_TERMS[:6],
}
WM_DIRECTIONS = (("total", "all"), ("object", "arms"), ("object", "legs"), ("body", "legs"), ("body", "arms"))
"""(objective, joints) of each WM-gradient direction."""
CONTACT_FLAGS = (
  "left_hand_object", "right_hand_object", "left_foot_object", "right_foot_object", "robot_object",
  "left_foot_floor", "right_foot_floor",
)  # fmt: skip
LIMB_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
FOOT_BODIES = LIMB_BODIES[2:]
CLASSES = ("free", "hand_object", "foot_object", "hand_foot_object", "body_object")
"""Contact class of a window: a hand and a foot both touch the object at some step; else
a hand does; else a foot does; else another robot body does; else nothing touches it."""
HANDS = ("none", "left", "right", "both")
GAITS = ("double", "single", "steps")
"""Feet on the floor: both throughout; at least one throughout, never both; touchdown
or liftoff within the window."""


def joint_pos(full: torch.Tensor, num_joints: int) -> torch.Tensor:
  """Joint positions of robot full states ``[root_pos 3, root_quat 4, qj, lin 3, ang 3, vj, ...]``."""
  return full[..., 7 : 7 + num_joints]


def objective_weights(name: str, device=None) -> torch.Tensor:
  """``(len(TERMS),)`` 0/1 weights that sum the objective's terms."""
  return torch.tensor([float(t in OBJECTIVES[name]) for t in TERMS], device=device)


def joint_masks(names: list[str]) -> dict[str, np.ndarray]:
  """Action columns of all joints, the arms (shoulder, elbow, wrist) and the legs (hip, knee, ankle)."""
  arms = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
  legs = np.array([any(k in n for k in ("hip", "knee", "ankle")) for n in names])
  return {"all": np.ones(len(names), bool), "arms": arms, "legs": legs}


def tracking_terms(aux, pos, rot, lin, ang, joint, action, last, tpos, tquat, tlin, tang, limits, dt) -> torch.Tensor:
  """``supermimic.utils.tracking_reward.tracking_reward`` term by term, ``(B, 8)`` in
  TRACK_TERMS order, each already weighted and dt-scaled (they sum to it)."""
  from mjlab.utils.lab_api.math import matrix_from_quat

  from supermimic.utils.helpers import rotation_error_magnitude
  from supermimic.utils.tracking_reward import _reanchor_targets

  tgt_pos, tgt_mat = _reanchor_targets(tpos, tquat, aux[..., :3], aux[..., 3:7])
  kernels = (
    (((pos[..., 0, :] - tpos[..., 0, :]) ** 2).sum(-1), 0.5, 0.3),
    (rotation_error_magnitude(rot[..., 0, :, :], matrix_from_quat(tquat[..., 0, :])) ** 2, 0.5, 0.4),
    (((pos - tgt_pos) ** 2).sum(-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(rot, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (((lin - tlin) ** 2).sum(-1).mean(-1), 1.0, 1.0),
    (((ang - tang) ** 2).sum(-1).mean(-1), 1.0, 3.14),
  )
  out = [w * torch.exp(-err / std**2) for err, w, std in kernels]
  out.append(-0.1 * ((action - last) ** 2).sum(-1))
  joint_pos, _ = joint.chunk(2, dim=-1)
  lo, hi = limits.unbind(-1)
  out.append(-2.0 * ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1))
  return dt * torch.stack(out, dim=-1)


def discount(terms: torch.Tensor, p: torch.Tensor, gamma: float, survival_masking: bool) -> torch.Tensor:
  """Running ``sum_{u<=t} gamma^u S_u r_u`` of ``(B, L, K)`` per-step terms with per-step
  termination probabilities ``p`` ``(B, L)``: ``S_0 = 1``, ``S_{u+1} = S_u (1 - p_u)``
  (``BpttPolicyLearner._imagine``). Index ``t`` of the result is ``J_{t+1}``."""
  B, L = p.shape
  g = gamma ** torch.arange(L, device=p.device, dtype=p.dtype)
  if survival_masking:
    alive = torch.cumprod(torch.cat([torch.ones_like(p[:, :1]), 1.0 - p[:, :-1]], dim=1), dim=1)
  else:
    alive = torch.ones_like(p)
  return torch.cumsum((g * alive)[..., None] * terms, dim=1)


def rms_unit(g: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """``g`` ``(n, L, A)`` restricted to the action columns in ``mask`` and scaled to unit
  per-element RMS over them; also returns that RMS before scaling, ``(n,)``."""
  g = g * mask.to(g.dtype)
  count = g.shape[1] * int(mask.sum())
  rms = (g.pow(2).sum(dim=(1, 2)) / count).sqrt()
  return g / rms.clamp(min=1e-20)[:, None, None], rms


def classify(flags: np.ndarray) -> dict[str, int | bool]:
  """Contact class, hands, hand/foot-object changes and gait of one window from the
  CONTACT_FLAGS of its states ``(H + 1, 7)``."""
  lh, rh, lf, rf, body, lff, rff = flags.T

  def changes(x) -> bool:
    return bool((np.diff(x.astype(np.int8)) != 0).any())

  hand, foot = bool((lh | rh).any()), bool((lf | rf).any())
  if hand and foot:
    cls = "hand_foot_object"
  elif hand:
    cls = "hand_object"
  elif foot:
    cls = "foot_object"
  elif body.any():
    cls = "body_object"
  else:
    cls = "free"
  hands = "both" if (lh & rh).any() else "left" if lh.any() else "right" if rh.any() else "none"
  if changes(lff) or changes(rff):
    gait = "steps"
  else:
    gait = "double" if bool((lff & rff).all()) else "single"
  return {
    "class": CLASSES.index(cls),
    "hands": HANDS.index(hands),
    "hand_change": changes(lh) or changes(rh),
    "foot_change": changes(lf) or changes(rf),
    "gait": GAITS.index(gait),
  }


def first_failure(series: dict[str, np.ndarray], dt: float) -> int:
  """The recorded step at which the protected evaluation declares a clip failed or
  fallen (body > 0.5 m; the object off for longer than 0.3 s; the pelvis 0.3 m low for
  0.3 s), or the number of steps if it never does."""
  import math

  from supermimic.hoi import evaluate as e

  n = len(series["body_err_m"])
  at = [n]
  bad = np.nonzero(series["body_err_m"] > e.BODY_FAIL_M)[0]
  if len(bad):
    at.append(int(bad[0]))
  off = (series["object_pos_err_m"] > e.OBJECT_POS_FAIL_M) | (series["object_ori_err_deg"] > e.OBJECT_ORI_FAIL_DEG)
  i = e._runs_at_least(off, int(math.floor(e.OBJECT_FAIL_S / dt + 1e-9)) + 1)
  if i is not None:
    at.append(i)
  i = e._runs_at_least(series["pelvis_drop_m"] > e.FALL_DROP_M, int(math.ceil(e.FALL_S / dt - 1e-9)))
  if i is not None:
    at.append(i)
  return min(at)


def contact_sensors():
  from mjlab.sensor import ContactMatch, ContactSensorCfg

  obj = ContactMatch(mode="body", pattern="object", entity="object")
  return (
    ContactSensorCfg(
      name="wmgrad_limb_object",
      primary=ContactMatch(mode="body", pattern=LIMB_BODIES, entity="robot"),
      secondary=obj,
      fields=("found", "force"),
      reduce="netforce",
    ),
    ContactSensorCfg(
      name="wmgrad_robot_object",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      secondary=obj,
      fields=("found", "force"),
      reduce="netforce",
    ),
    ContactSensorCfg(
      name="wmgrad_foot_floor",
      primary=ContactMatch(mode="body", pattern=FOOT_BODIES, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
    ),
  )


# ---------------------------------------------------------------------- scoring


class Scorer:
  """Per-step reward terms and soft termination of a (predicted or simulated) state,
  exactly as the world model scores its imagined steps."""

  def __init__(self, rep, motion, wm_env, gamma: float, survival_masking: bool):
    self.rep, self.motion, self.wm = rep, motion, wm_env
    self.gamma, self.survival = gamma, survival_masking
    self.weights = {k: objective_weights(k, rep._soft_joint_pos_limits.device) for k in OBJECTIVES}

  def ref(self, m):
    return self.motion.body_state(m)

  def step(self, rep_n, aux_n, joint_n, action, last, m) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, 15)`` terms in TERMS order and ``(B,)`` termination probability of the
    post-step state ``rep_n`` / ``aux_n``, scored against reference frame ``m``."""
    from supermimic.hoi import terms as hoi_terms

    rep, lib = self.rep, self.rep.lib
    ref_pos, ref_quat, ref_lin, ref_ang = self.ref(m)
    bodies = rep.world_frame_bodies(aux_n, rep_n)
    track = tracking_terms(
      aux_n, *bodies, joint_n, action, last, ref_pos, ref_quat, ref_lin, ref_ang, rep._soft_joint_pos_limits, rep.dt
    )
    lin, ang = rep._object_world_vel(aux_n, rep_n)
    hoi = hoi_terms.hoi_reward_terms(
      rep.task, aux_n[..., 7:10], aux_n[..., 10:14], lin, ang,
      lib.object_pos_w[m], lib.object_quat_w[m], lib.object_lin_vel_w[m], lib.object_ang_vel_w[m],
      bodies[0][:, rep._wrist_idx], ref_pos[:, rep._wrist_idx], rep._gap(rep_n), lib.hand_contact[m],
    )  # fmt: skip
    hoi = torch.stack([rep.dt * rep.reward_weights[k] * hoi[k] for k in HOI_TERMS], dim=-1)
    self.wm.motion_times = m
    p = self.wm._compute_term_prob(aux_n, ref_pos, ref_quat)
    return torch.cat([track, hoi], dim=-1), p

  def reference_reward(self, rep_n, aux_n, joint_n, action, last, m) -> torch.Tensor:
    """The representation's own reward of the same step (for the consistency check)."""
    ref = self.ref(m)
    return self.rep.compute_wm_reward_from_reference(rep_n, aux_n, joint_n, action, last, *ref, motion_times=m)

  def states(self, full: torch.Tensor):
    rep_n = self.rep.represent(full)
    return rep_n, self.rep.extract_aux_state(full), self.rep.joint_state(rep_n)

  def sim(self, full_next, actions, prev_action, m0) -> tuple[torch.Tensor, torch.Tensor]:
    """Terms ``(B, L, 15)`` and termination probabilities ``(B, L)`` of simulated
    post-step states ``full_next`` ``(B, L, D)`` reached by ``actions`` ``(B, L, A)``
    from a state whose previous action was ``prev_action`` and reference frame ``m0``."""
    B, L = actions.shape[:2]
    rep_n, aux_n, joint_n = self.states(full_next.reshape(B * L, -1))
    last = torch.cat([prev_action[:, None], actions[:, :-1]], dim=1).reshape(B * L, -1)
    m = (m0[:, None] + torch.arange(L, device=m0.device)).reshape(-1)
    terms, p = self.step(rep_n, aux_n, joint_n, actions.reshape(B * L, -1), last, m)
    return terms.view(B, L, -1), p.view(B, L)

  def returns(self, terms, p) -> torch.Tensor:
    return discount(terms, p, self.gamma, self.survival)


def wm_rollout(dyn, scorer: Scorer, start: dict, actions: torch.Tensor):
  """Open-loop WM rollout of ``actions`` ``(B, L, A)`` from the start states: per-step
  terms ``(B, L, 15)``, termination probabilities ``(B, L)``, predicted aux states
  ``(B, L, 15)`` and joint positions ``(B, L, J)``."""
  rep = scorer.rep
  rep_s, aux, _ = scorer.states(start["full"])
  last, ctx, m = start["prev_action"], start["sim_ctx"], start["m"]
  prev_cmd = start["prev_cmd"] if dyn.prev_command else None
  terms, ps, auxs, joints = [], [], [], []
  for t in range(actions.shape[1]):
    a = actions[:, t]
    aux, rep_s = dyn(rep_s, a, aux, ctx, prev_cmd)
    joint = rep.joint_state(rep_s)
    r, p = scorer.step(rep_s, aux, joint, a, last, m + t)
    terms.append(r)
    ps.append(p)
    auxs.append(aux)
    joints.append(joint[..., : rep.num_joints])
    last = a
    if prev_cmd is not None:
      prev_cmd = dyn.proc(a)
  stack = lambda xs: torch.stack(xs, dim=1)  # noqa: E731
  return stack(terms), stack(ps), stack(auxs), stack(joints)


def wm_returns(dyn, scorer, start, actions, chunk: int = 8192) -> torch.Tensor:
  """``J_L`` ``(B, 15)`` of every action sequence in the WM, without gradients."""
  out = []
  with torch.no_grad():
    for lo in range(0, actions.shape[0], chunk):
      sl = slice(lo, lo + chunk)
      r, p, _, _ = wm_rollout(dyn, scorer, {k: v[sl] for k, v in start.items()}, actions[sl])
      out.append(scorer.returns(r, p)[:, -1])
  return torch.cat(out)


def wm_gradients(dyn, scorer, start, actions, chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
  """``J_L`` ``(B, 15)`` and the gradients of the total, object and body objectives with
  respect to ``actions``, ``(B, 3, L, A)``."""
  names = tuple(OBJECTIVES)
  Js, gs = [], []
  for lo in range(0, actions.shape[0], chunk):
    sl = slice(lo, lo + chunk)
    a = actions[sl].detach().clone().requires_grad_(True)
    with torch.enable_grad():
      r, p, _, _ = wm_rollout(dyn, scorer, {k: v[sl] for k, v in start.items()}, a)
      J = scorer.returns(r, p)[:, -1]
      grads = []
      for i, name in enumerate(names):
        (g,) = torch.autograd.grad((J * scorer.weights[name]).sum(), a, retain_graph=i < len(names) - 1)
        grads.append(g)
    Js.append(J.detach())
    gs.append(torch.stack(grads, dim=1))
  return torch.cat(Js), torch.cat(gs)


# -------------------------------------------------------------------- simulator


def make_recorder(base):
  from supermimic.tasks.task_spec import build_actor_obs_td

  class Recorder(base):
    """HoiEvaluator that keeps simulator snapshots, actions and contacts."""

    def __init__(self, runner, library):
      import mujoco

      super().__init__(runner, library)
      raw = self.env.unwrapped
      m = raw.sim.mj_model
      self.robot = raw.scene["robot"]
      free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
      obj_body = int(self.cmd.object.indexing.body_ids[0])
      self.object_adr = next(int(m.jnt_qposadr[j]) for j in free if m.jnt_bodyid[j] == obj_body)
      self.robot_adr = next(int(m.jnt_qposadr[j]) for j in free if m.jnt_bodyid[j] != obj_body)
      self.limb = raw.scene["wmgrad_limb_object"]
      self.body = raw.scene["wmgrad_robot_object"]
      self.floor = raw.scene["wmgrad_foot_floor"]
      self.limb_order = self._order(self.limb, LIMB_BODIES)
      self.floor_order = self._order(self.floor, FOOT_BODIES)
      buffers = {
        id(a._delay_buffer): a._delay_buffer
        for a in self.robot.actuators
        if getattr(a, "_delay_buffer", None) is not None
      }
      if len(buffers) > 1:
        raise ValueError(f"expected one fused command-delay buffer, found {len(buffers)}")
      self.delay = next(iter(buffers.values()), None)
      self.has_warmstart = hasattr(raw.sim.data, "qacc_warmstart")
      term = raw.action_manager.get_term(raw.action_manager.active_terms[0])
      self.action_names = list(term.target_names)

    def _order(self, sensor, bodies):
      names = sensor.primary_names
      return torch.as_tensor([next(i for i, n in enumerate(names) if n.endswith(b)) for b in bodies], device=self.env.unwrapped.device)

    def contact_flags(self) -> torch.Tensor:
      """``(N, 7)`` CONTACT_FLAGS of the current state."""
      limb = self.limb.data.found[:, self.limb_order] > 0
      body = self.body.data.found.reshape(self.env.num_envs, -1).amax(-1, keepdim=True) > 0
      floor = self.floor.data.found[:, self.floor_order] > 0
      return torch.cat([limb, body, floor], dim=1)

    def delay_lag0(self) -> torch.Tensor | None:
      """The newest entry of the command-delay buffer, ``(N, targets, 3)``."""
      if self.delay is None:
        return None
      return self.delay._buffer[0].clone()

    def finite(self, dones) -> torch.Tensor:
      raw, obj = self.env.unwrapped, self.cmd.object
      ok = torch.isfinite(self.robot.data.root_link_pos_w).all(-1) & torch.isfinite(obj.data.root_link_pos_w).all(-1)
      tm = raw.termination_manager
      if "nonfinite_state" in tm.active_terms:
        ok &= ~tm.get_term("nonfinite_state").bool()
      return ok & ~dones.bool()

    def actor_action(self, obs, actor) -> torch.Tensor:
      raw, cmd, rep = self.env.unwrapped, self.cmd, self.rep
      full = obs["full_state"]
      rep_state, aux = rep.represent(full), rep.extract_aux_state(full)
      sim_ctx = self.runner._sim_context.read(raw)
      sensor = rep.compute_actor_sensor(rep_state, sim_ctx, aux_state=aux, sim_actor_obs=None, noisy=False)
      goal = self.task.extract_training_goal(cmd.motion, cmd.time_steps, aux)
      cols = rep.context_columns
      td = build_actor_obs_td({"motion": goal}, sensor.unsqueeze(1), context=None if cols is None else sim_ctx[:, cols])
      return actor(td)

    @torch.no_grad()
    def record(self, warmup: int, stride: int) -> dict:
      """Phase 1: every clip once. Returns CPU arrays: per step (T, N, ...) ``action``,
      ``motion_time``, ``full_next`` (post-step full state), ``flags`` (post-step
      contacts), ``valid``, ``env_reward``; per snapshot step (S, N, ...) the snapshot
      fields; the eval's per-step series and verdict table; the delay checks."""
      import wandb

      env, raw, cmd = self.env, self.env.unwrapped, self.cmd
      obj, origins, d = cmd.object, raw.scene.env_origins, raw.sim.data
      actor = self._actor()
      actor.eval()
      obs, _ = env.reset()
      n = env.num_envs
      active = torch.ones(n, dtype=torch.bool, device=raw.device)
      diverged = torch.zeros_like(active)
      rec = {k: [] for k in (*self.series_keys(), "valid")}
      steps, snaps, snap_steps = defaultdict(list), defaultdict(list), []
      lag_spread, proc_diff = 0.0, 0.0
      proc = self.runner._dynamics.proc
      flags_prev = self.contact_flags()
      for k in range(self.max_steps):
        if not bool(active.any()):
          break
        action = self.actor_action(obs, actor)
        m = cmd.time_steps.clone()
        prev_action = raw.action_manager.action.clone()
        if k >= warmup and (k - warmup) % stride == 0:
          qpos = d.qpos.clone()
          for adr in (self.robot_adr, self.object_adr):
            qpos[:, adr : adr + 3] -= origins
          snap = {
            "qpos": qpos, "qvel": d.qvel.clone(), "ctrl": d.ctrl.clone(), "full": obs["full_state"].clone(),
            "prev_action": prev_action, "prev_cmd": proc(prev_action), "m": m,
            "sim_ctx": self.runner._sim_context.read(raw).clone(), "eplen": raw.episode_length_buf.clone(),
            "flags_prev": flags_prev.clone(),
          }  # fmt: skip
          if self.has_warmstart:
            snap["warm"] = d.qacc_warmstart.clone()
          lag0 = self.delay_lag0()
          if lag0 is not None:
            snap["delay"] = lag0
            cb = self.delay._buffer
            for lag in range(1, cb.max_length):
              lag_spread = max(lag_spread, float((cb[lag] - cb[0]).abs()[active].max()))
            proc_diff = max(proc_diff, float((lag0[..., 0] - proc(prev_action)).abs()[active].max()))
          for key, v in snap.items():
            snaps[key].append(v.cpu())
          snap_steps.append(k)
        obs, rewards, dones, _ = env.step(action)
        ok = self.finite(dones)
        diverged |= active & ~self.finite(torch.zeros_like(dones))
        valid = active & ok
        self._record(rec, valid, self.robot, obj, origins)
        flags_prev = self.contact_flags()
        steps["action"].append(action.cpu())
        steps["motion_time"].append(m.cpu())
        steps["full_next"].append(obs["full_state"].cpu())
        steps["flags"].append(flags_prev.cpu())
        steps["env_reward"].append(rewards.cpu())
        active &= valid
      out = {k: torch.stack(v).numpy() for k, v in steps.items()}
      out["valid"] = torch.stack(rec["valid"]).cpu().numpy()
      out["series"] = {k: torch.stack(v).cpu().numpy() for k, v in rec.items() if k != "valid"}
      out["snap"] = {k: torch.stack(v) for k, v in snaps.items()}
      out["snap_steps"] = np.asarray(snap_steps)
      table = self._report(rec, diverged.cpu().numpy(), wandb)["Eval/clips_table"]
      out["verdicts"] = [dict(zip(table.columns, r, strict=True)) for r in table.data]
      out["checks"] = {"delay_lag_spread_max": lag_spread, "delay_vs_proc_max": proc_diff, "qacc_warmstart": self.has_warmstart}
      return out

    @staticmethod
    def series_keys():
      from supermimic.hoi.evaluate import DIAGNOSTICS

      return (*DIAGNOSTICS, "pelvis_drop_m", "ref_time_s")

  return Recorder


class Brancher:
  """Replays action sequences open loop from window snapshots, packing them into the
  worlds that hold each window's object variant."""

  def __init__(self, ev, win: dict, scorer: Scorer):
    self.ev, self.win, self.scorer = ev, win, scorer
    raw = ev.env.unwrapped
    self.raw, self.d, self.origins = raw, raw.sim.data, raw.scene.env_origins
    wv = ev.cmd.world_variant
    self.nvar = int(wv.max()) + 1
    self.worlds = [torch.nonzero(wv == v).squeeze(-1) for v in range(self.nvar)]
    self.num_actions = ev.env.num_actions
    self.term = raw.action_manager.get_term(raw.action_manager.active_terms[0])
    self.env_steps = 0

  def restore(self, ids: torch.Tensor, w: torch.Tensor) -> None:
    ev, win, d, raw = self.ev, self.win, self.d, self.raw
    qpos = win["qpos"][w].clone()
    for adr in (ev.robot_adr, ev.object_adr):
      qpos[:, adr : adr + 3] += self.origins[ids]
    torch.cuda.synchronize()
    d.qpos[ids] = qpos
    d.qvel[ids] = win["qvel"][w]
    d.ctrl[ids] = win["ctrl"][w]
    if "warm" in win:
      d.qacc_warmstart[ids] = win["warm"][w]
    if "delay" in win:
      full = torch.zeros((raw.num_envs, *win["delay"].shape[1:]), device=raw.device, dtype=win["delay"].dtype)
      full[ids] = win["delay"][w]
      ev.delay.backfill(full, ids)
    raw.episode_length_buf[ids] = win["eplen"][w]
    am = raw.action_manager
    am._action[ids] = win["prev_action"][w]
    am._prev_action[ids] = win["prev_action"][w]
    self.term._raw_actions[ids] = win["prev_action"][w]
    ev.cmd.set_time_steps(ids, win["m"][w])
    torch.cuda.synchronize()
    raw.sim.forward()

  @torch.no_grad()
  def run(self, w: torch.Tensor, actions: torch.Tensor, prefix: bool = False, states: bool = False) -> dict:
    """Replay ``actions`` ``(S, L, A)`` from windows ``w`` ``(S,)``. Returns ``J``
    (``(S, L, 15)`` running returns with ``prefix``, else ``(S, 15)``), ``valid`` (no
    reset or divergence), ``changed`` (bits of CONTACT_FLAGS that differ from the
    recording at some step) and with ``states`` the simulated root / object positions and
    joint positions ``(S, L, 3 + 3 + J)``."""
    ev, win, raw = self.ev, self.win, self.raw
    S, L, A = actions.shape
    J = torch.zeros((S, L if prefix else 1, len(TERMS)), device=raw.device)
    valid_out = torch.zeros(S, dtype=torch.bool, device=raw.device)
    changed_out = torch.zeros(S, dtype=torch.int32, device=raw.device)
    nj = ev.rep.num_joints
    st_out = torch.zeros((S, L, 6 + nj), device=raw.device) if states else None
    var = win["variant"][w]
    queues = [torch.nonzero(var == v).squeeze(-1) for v in range(self.nvar)]
    ptr = [0] * self.nvar
    bits = 2 ** torch.arange(len(CONTACT_FLAGS), device=raw.device, dtype=torch.int32)
    act = torch.zeros((raw.num_envs, A), device=raw.device)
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
      B = len(seqs)
      full_next = torch.empty((B, L, win["full"].shape[-1]), device=raw.device)
      flags = torch.empty((B, L, len(CONTACT_FLAGS)), dtype=torch.bool, device=raw.device)
      valid = torch.ones(B, dtype=torch.bool, device=raw.device)
      for t in range(L):
        act.zero_()
        act[ids] = actions[seqs, t]
        obs, _, dones, _ = ev.env.step(act)
        self.env_steps += 1
        valid &= ev.finite(dones)[ids]
        full_next[:, t] = obs["full_state"][ids]
        flags[:, t] = ev.contact_flags()[ids]
      terms, p = self.scorer.sim(full_next, actions[seqs], win["prev_action"][ws], win["m"][ws])
      ret = self.scorer.returns(terms, p)
      J[seqs] = ret if prefix else ret[:, -1:]
      valid_out[seqs] = valid & torch.isfinite(ret).all(-1).all(-1)
      diff = (flags != win["flags"][ws, 1 : L + 1]).any(dim=1)
      changed_out[seqs] = (diff.int() * bits).sum(-1).int()
      if states:
        aux = ev.rep.extract_aux_state(full_next)
        st_out[seqs] = torch.cat([aux[..., :3], aux[..., 7:10], joint_pos(full_next, nj)], dim=-1)
    out = {"J": J if prefix else J[:, 0], "valid": valid_out, "changed": changed_out}
    if states:
      out["states"] = st_out
    return out


# ------------------------------------------------------------------------- main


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
  env = create_env(env_cfg, 128, device)
  runner = SuperMimicRunner(env=env, cfg=cfg, task_id="SuperMimic-HOI-G1", device=device)
  ckpt = Path(args.ckpt)

  def load(name: str):
    return torch.load(ckpt / name, map_location=device, weights_only=False)

  runner._wm.load_bundle(load("world_model.pt"))
  runner.policy_learner.actor.load_state_dict(load("actor.pt"))
  if runner.policy_learner.ema_actor is not None:
    runner.policy_learner.ema_actor.load_state_dict(load("actor_ema.pt"))
  return runner


def select_windows(recorded, meta, horizons, warmup, per_cell, seed, dt):
  """Candidate windows of the recording, classified per horizon, and the stratified draw."""
  valid, flags, snap_steps = recorded["valid"], recorded["flags"], recorded["snap_steps"]
  T, N = valid.shape
  hmax = max(horizons)
  series = recorded["series"]
  fail_at = np.array([
    first_failure({k: v[valid[:, c], c] for k, v in series.items()}, dt) for c in range(N)
  ])  # fmt: skip
  rows = []
  for si, k in enumerate(snap_steps):
    if k < warmup or k + hmax > T:
      continue
    ok = valid[k : k + hmax].all(0) & valid[:k].all(0)
    for c in np.nonzero(ok)[0]:
      # States s_k .. s_{k+H}: s_k is the post-step state of step k - 1.
      f = flags[k - 1 : k + hmax, c]
      cls = {h: classify(f[: h + 1]) for h in horizons}
      rows.append({"snap": si, "step": int(k), "world": int(c), "on_track": bool(k <= fail_at[c]), "cls": cls})
  rng = np.random.default_rng(seed)
  cells = defaultdict(list)
  for i, r in enumerate(rows):
    top = r["cls"][hmax]
    name = CLASSES[top["class"]]
    key = (name, meta[r["world"]]["type"]) if name != "free" else (name, GAITS[top["gait"]])
    cells[key].append(i)
  chosen = []
  for key in sorted(cells):
    idx = cells[key]
    chosen += sorted(rng.choice(idx, size=min(per_cell, len(idx)), replace=False).tolist())
  return rows, [rows[i] for i in sorted(chosen)], {f"{a}/{b}": len(v) for (a, b), v in sorted(cells.items())}


def gather_windows(recorded, chosen, horizons, device) -> dict:
  hmax = max(horizons)
  snap = recorded["snap"]
  si = torch.as_tensor([r["snap"] for r in chosen])
  c = torch.as_tensor([r["world"] for r in chosen])
  win = {k: v[si, c].to(device) for k, v in snap.items() if k != "flags_prev"}
  k = np.array([r["step"] for r in chosen])
  cn = c.numpy()
  span = k[:, None] + np.arange(hmax)[None]
  win["base_actions"] = torch.as_tensor(recorded["action"][span, cn[:, None]], device=device)
  win["base_full"] = torch.as_tensor(recorded["full_next"][span, cn[:, None]], device=device)
  rows = k[:, None] - 1 + np.arange(hmax + 1)[None]
  win["flags"] = torch.as_tensor(recorded["flags"][rows, cn[:, None]], device=device)
  win["env_reward"] = torch.as_tensor(recorded["env_reward"][span, cn[:, None]], device=device)
  if not torch.equal(win["flags"][:, 0].cpu(), snap["flags_prev"][si, c]):
    raise RuntimeError("window contact flags are misaligned with the snapshots")
  win["world"] = c.to(device)
  return win


def window_variants(win: dict, world_variant: torch.Tensor) -> torch.Tensor:
  """The object variant of each window's world (branch worlds must hold the same one)."""
  return world_variant[win["world"]]


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  for a in ("--wandb-run", "--train-lib", "--lib", "--ckpt", "--out"):
    ap.add_argument(a, required=True)
  ap.add_argument("--horizons", default="1,2,4,8,16,32")
  ap.add_argument("--alphas", default="0.003,0.01,0.03,0.1", help="step sizes, per-element RMS in raw action units")
  ap.add_argument("--fd-alpha", type=float, default=0.01, help="one of --alphas; its minus side is also replayed")
  ap.add_argument("--random-dirs", type=int, default=2, help="random directions over all joints")
  ap.add_argument("--replicas", type=int, default=4)
  ap.add_argument("--stride", type=int, default=25, help="steps between snapshots")
  ap.add_argument("--warmup", type=int, default=5, help="first snapshot step of a clip")
  ap.add_argument("--per-cell", type=int, default=250)
  ap.add_argument("--chunk", type=int, default=1024, help="windows per branch chunk")
  ap.add_argument("--oracle-windows", type=int, default=600)
  ap.add_argument("--oracle-dirs", type=int, default=32)
  ap.add_argument("--oracle-sigma", type=float, default=0.01)
  ap.add_argument("--oracle-horizons", default="4,16,32")
  ap.add_argument("--opt-steps", type=int, default=8)
  ap.add_argument("--opt-step", type=float, default=0.01, help="RMS step of each ascent iterate")
  ap.add_argument("--opt-horizons", default="8,32")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--resume", action="store_true",
                  help="continue an interrupted run in --out: reuse its windows and skip finished stages")
  args = ap.parse_args()

  horizons = sorted(int(h) for h in args.horizons.split(","))
  alphas = [float(a) for a in args.alphas.split(",")]
  if args.fd_alpha not in alphas:
    raise ValueError("--fd-alpha must be one of --alphas")
  if args.replicas < 2:
    raise ValueError("--replicas must be at least 2 (the noise floor is their spread)")
  hmax = max(horizons)
  oracle_h = [int(h) for h in args.oracle_horizons.split(",") if h] if args.oracle_windows > 0 else []
  opt_h = [int(h) for h in args.opt_horizons.split(",") if h] if args.opt_steps > 0 else []
  if max([hmax, *oracle_h, *opt_h]) > hmax:
    raise ValueError("oracle / optimisation horizons must not exceed the largest --horizons")

  from supermimic.envs.world_model_env import WorldModelEnv
  from supermimic.hoi import evaluate

  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  if (out / "config.json").exists():
    raise FileExistsError(f"{out}/config.json exists: that run finished")
  state_path = out / "windows_state.pt"
  resume = args.resume and state_path.exists()
  if state_path.exists() and not args.resume:
    raise FileExistsError(f"{state_path} exists: pass --resume to continue that run")
  stale = [p.name for p in out.glob("*.npz") if p.name != "windows.npz"]
  if not resume and stale:
    raise FileExistsError(f"{out} holds results of another window selection: {stale}")
  device = "cuda:0"
  t_start = time.time()
  torch.manual_seed(args.seed)
  runner = build_runner(args, device)
  base_cfg = evaluate.hoi_eval_env_cfg

  def eval_cfg_with_sensors(library, *a, **k):
    cfg = base_cfg(library, *a, **k)
    cfg.scene.sensors = (*cfg.scene.sensors, *contact_sensors())
    return cfg

  evaluate.hoi_eval_env_cfg = eval_cfg_with_sensors
  ev = make_recorder(evaluate.HoiEvaluator)(runner, args.lib)
  dyn = runner._dynamics
  dyn.eval()
  dyn.requires_grad_(False)
  ev.rep.requires_grad_(False)
  pcfg = runner.cfg.policy
  gamma, survival = float(pcfg.gamma), bool(pcfg.survival_masking)
  wm = WorldModelEnv(
    dynamics=dyn, representation=ev.rep, env=runner.env, batch_size=1, replay_buffer=None,
    task_specs=[ev.task], history_length=runner.cfg.history_length,
    termination_softness=runner.cfg.termination_softness, device=device,
  )  # fmt: skip
  wm.motion = ev.cmd.motion  # score against the replayed library, not the training one
  scorer = Scorer(ev.rep, ev.cmd.motion, wm, gamma, survival)
  masks_np = joint_masks(ev.action_names)
  masks = {k: torch.as_tensor(v, device=device) for k, v in masks_np.items()}
  print(f"[cfg] gamma {gamma}, survival masking {survival}, BPTT horizon {pcfg.horizon}, history "
        f"{runner.cfg.history_length}, prev_command {dyn.prev_command}, physics {ev.physics}; "
        f"arms {int(masks_np['arms'].sum())} / legs {int(masks_np['legs'].sum())} of {len(ev.action_names)} joints", flush=True)  # fmt: skip

  tot = objective_weights("total", device)
  if resume:
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    win = {k: v.to(device) for k, v in state["win"].items()}
    n = int(win["m"].shape[0])
    checks = json.loads((out / "checks.json").read_text()) if (out / "checks.json").exists() else state["checks"]
    print(f"[resume] {n} windows from {state_path}", flush=True)
  else:
    win, checks = record_and_select(args, ev, scorer, horizons, out, device, t_start)
    n = int(win["m"].shape[0])
    tmp = out / "windows_state.tmp.pt"
    torch.save({"win": {k: v.cpu() for k, v in win.items()}, "checks": checks}, tmp)
    os.replace(tmp, state_path)
  write_checks(out, checks)
  start = {k: win[k] for k in ("full", "prev_action", "prev_cmd", "sim_ctx", "m")}
  brancher = Brancher(ev, win, scorer)
  nj = ev.rep.num_joints
  sim_aux = ev.rep.extract_aux_state(win["base_full"])

  if not (out / "baseline.npz").exists():
    baseline(args, out, win, start, scorer, dyn, brancher, horizons, checks, sim_aux, nj, tot, t_start)
    write_checks(out, checks)

  # 3. branch
  dir_names = [f"wm/{o}/{mk}" for o, mk in WM_DIRECTIONS]
  dir_names += [f"random{r}/all" for r in range(args.random_dirs)] + ["random/arms", "random/legs"]
  dir_masks = [mk for _, mk in WM_DIRECTIONS] + ["all"] * args.random_dirs + ["arms", "legs"]
  layout = [(j, a, 1) for j in range(len(dir_names)) for a in alphas]
  layout += [(j, args.fd_alpha, -1) for j in range(len(WM_DIRECTIONS))]
  fd_checks = checks.setdefault("wm_grad_vs_fd", {})
  for h in horizons:
    if (out / f"h{h}.npz").exists():
      continue
    gen = torch.Generator(device=device).manual_seed(args.seed * 1009 + h)
    t_h = time.time()
    res = defaultdict(list)
    for lo in range(0, n, args.chunk):
      wi = torch.arange(lo, min(lo + args.chunk, n), device=device)
      st = {k: v[wi] for k, v in start.items()}
      a0 = win["base_actions"][wi, :h]
      J0, g = wm_gradients(dyn, scorer, st, a0)
      dirs, rms = [], []
      for o, mk in WM_DIRECTIONS:
        u, r = rms_unit(g[:, list(OBJECTIVES).index(o)], masks[mk])
        dirs.append(u)
        rms.append(r)
      for mk in dir_masks[len(WM_DIRECTIONS) :]:
        dirs.append(rms_unit(torch.randn(a0.shape, generator=gen, device=device), masks[mk])[0])
      dirs = torch.stack(dirs, dim=1)  # (b, D, h, A)
      D_wm = torch.einsum("bdla,bola->bdo", dirs, g)  # g_objective . direction
      seq = torch.stack([a0 + s * a * dirs[:, j] for j, a, s in layout], dim=1)  # (b, S, h, A)
      b, S = seq.shape[:2]
      flat_w = wi.repeat_interleave(S)
      flat = seq.reshape(b * S, h, -1)
      J_wm = wm_returns(dyn, scorer, {k: v[flat_w] for k, v in start.items()}, flat).view(b, S, -1)
      sim = brancher.run(flat_w, flat)
      res["J_sim"].append(sim["J"].view(b, S, -1))
      res["valid"].append(sim["valid"].view(b, S))
      res["changed"].append(sim["changed"].view(b, S))
      res["J_wm"].append(J_wm)
      res["J_wm0"].append(J0)
      res["grad_rms"].append(torch.stack(rms, dim=1))
      res["D_wm"].append(D_wm)
      if lo == 0:  # autograd against a WM central difference
        k = min(64, b)
        eps = 1e-3
        d0 = dirs[:k, 0]
        sk = {key: v[:k] for key, v in st.items()}
        jp = (wm_returns(dyn, scorer, sk, a0[:k] + eps * d0) * tot).sum(-1)
        jm = (wm_returns(dyn, scorer, sk, a0[:k] - eps * d0) * tot).sum(-1)
        fd = (jp - jm) / (2 * eps)
        rel = (fd - D_wm[:k, 0, 0]).abs() / D_wm[:k, 0, 0].abs().clamp(min=1e-12)
        fd_checks[str(h)] = {"rel_err_median": float(rel.median()), "rel_err_p90": float(rel.quantile(0.9))}
    save_npz(out / f"h{h}.npz", **{k: torch.cat(v).cpu().numpy() for k, v in res.items()})
    write_checks(out, checks)
    print(f"[branch] H={h}: {time.time() - t_h:.0f} s, WM grad FD check {fd_checks[str(h)]}", flush=True)

  # 4. oracle
  rng = np.random.default_rng(args.seed + 2)
  oracle_w = np.sort(rng.permutation(n)[: min(args.oracle_windows, n)])
  for h in oracle_h:
    if (out / f"oracle_h{h}.npz").exists():
      continue
    gen = torch.Generator(device=device).manual_seed(args.seed * 1009 + 500 + h)
    t_h = time.time()
    res = defaultdict(list)
    for lo in range(0, len(oracle_w), max(1, args.chunk // 4)):
      wi = torch.as_tensor(oracle_w[lo : lo + max(1, args.chunk // 4)], device=device)
      st = {k: v[wi] for k, v in start.items()}
      a0 = win["base_actions"][wi, :h]
      _, g = wm_gradients(dyn, scorer, st, a0)
      u = torch.randn((len(wi), args.oracle_dirs, *a0.shape[1:]), generator=gen, device=device)
      d0 = rms_unit(g[:, 0], masks["all"])[0]
      probes = torch.cat([u, d0[:, None]], dim=1)  # (b, N + 1, h, A)
      sig = args.oracle_sigma
      seq = torch.cat([a0[:, None] + sig * probes, a0[:, None] - sig * probes], dim=1)
      b, S = seq.shape[:2]
      flat_w = wi.repeat_interleave(S)
      sim = brancher.run(flat_w, seq.reshape(b * S, h, -1))
      J = sim["J"].view(b, 2, args.oracle_dirs + 1, -1)
      res["J_plus"].append(J[:, 0])
      res["J_minus"].append(J[:, 1])
      res["valid"].append(sim["valid"].view(b, 2, -1).all(1))
      res["gu"].append(torch.einsum("bnla,bola->bno", u, g))
      res["window"].append(wi)
    save_npz(out / f"oracle_h{h}.npz", sigma=args.oracle_sigma, **{k: torch.cat(v).cpu().numpy() for k, v in res.items()})
    print(f"[oracle] H={h}: {len(oracle_w)} windows, {time.time() - t_h:.0f} s", flush=True)

  # 5. optimise
  for h in opt_h:
    if (out / f"opt_h{h}.npz").exists():
      continue
    t_h = time.time()
    res = defaultdict(list)
    for lo in range(0, n, args.chunk):
      wi = torch.arange(lo, min(lo + args.chunk, n), device=device)
      st = {k: v[wi] for k, v in start.items()}
      a = win["base_actions"][wi, :h].clone()
      iterates, J_wm = [], []
      for _ in range(args.opt_steps):
        J0, g = wm_gradients(dyn, scorer, st, a)
        J_wm.append(J0)
        a = a + args.opt_step * rms_unit(g[:, 0], masks["all"])[0]
        iterates.append(a)
      J_wm.append(wm_returns(dyn, scorer, st, a))
      seq = torch.stack(iterates, dim=1)
      b, S = seq.shape[:2]
      sim = brancher.run(wi.repeat_interleave(S), seq.reshape(b * S, h, -1))
      res["J_sim"].append(sim["J"].view(b, S, -1))
      res["valid"].append(sim["valid"].view(b, S))
      res["J_wm"].append(torch.stack(J_wm, dim=1))
    save_npz(out / f"opt_h{h}.npz", step=args.opt_step, **{k: torch.cat(v).cpu().numpy() for k, v in res.items()})
    print(f"[optimize] H={h}: {time.time() - t_h:.0f} s", flush=True)

  config = {
    "args": vars(args), "horizons": horizons, "alphas": alphas, "terms": TERMS, "objectives": OBJECTIVES,
    "contact_flags": CONTACT_FLAGS, "classes": CLASSES, "hands": HANDS, "gaits": GAITS,
    "directions": dir_names, "direction_masks": dir_masks, "wm_directions": [list(x) for x in WM_DIRECTIONS],
    "layout": [[dir_names[j], a, s] for j, a, s in layout], "joint_names": ev.action_names,
    "masks": {k: v.tolist() for k, v in masks_np.items()}, "gamma": gamma, "survival_masking": survival,
    "bptt_horizon": int(pcfg.horizon), "dt": ev.dt, "physics": ev.physics, "oracle_windows": oracle_w.tolist(),
    "resumed": resume, "env_steps_this_session": brancher.env_steps, "seconds_this_session": time.time() - t_start,
  }  # fmt: skip
  write_checks(out, checks)
  (out / "config.json").write_text(json.dumps(config, indent=1))
  print(f"[done] {n} windows, {brancher.env_steps} env steps, {time.time() - t_start:.0f} s; saved {out}", flush=True)


def save_npz(path: Path, **arrays) -> None:
  """Write an .npz atomically, so an interrupted run never leaves a partial stage behind."""
  tmp = path.with_name(path.stem + ".tmp.npz")
  np.savez(tmp, **arrays)
  os.replace(tmp, path)


def write_checks(out: Path, checks: dict) -> None:
  tmp = out / "checks.tmp.json"
  tmp.write_text(json.dumps(checks, indent=1))
  os.replace(tmp, out / "checks.json")


def record_and_select(args, ev, scorer, horizons, out, device, t_start) -> tuple[dict, dict]:
  """Stages 1 and 2 plus the reward consistency check: the chosen windows' tensors
  (snapshots, the policy's actions, recorded states and contacts) and the checks."""
  hmax = max(horizons)
  raw = ev.env.unwrapped
  # 1. record
  recorded = ev.record(args.warmup, args.stride)
  T = recorded["valid"].shape[0]
  print(f"[record] {T} steps x {raw.num_envs} worlds, {len(recorded['snap_steps'])} snapshot steps, "
        f"{time.time() - t_start:.0f} s; delay checks {recorded['checks']}", flush=True)  # fmt: skip

  # 2. select
  clips_json = json.loads((Path(args.lib) / "hoi" / "clips.json").read_text())
  splits = [c.get("split", "") for c in clips_json]
  rows, chosen, cell_counts = select_windows(
    recorded, ev.meta, horizons, args.warmup, args.per_cell, args.seed, ev.dt
  )
  n = len(chosen)
  print(f"[select] {len(rows)} candidate windows, {n} chosen; cells {cell_counts}", flush=True)
  win = gather_windows(recorded, chosen, horizons, device)
  win["variant"] = window_variants(win, ev.cmd.world_variant)
  clip_start = ev.clip_frame0.cpu().numpy()
  with (out / "windows.csv").open("w", newline="") as f:
    cols = ["window", "clip", "split", "type", "kind", "clip_pass", "world", "step", "ref_frame", "on_track"]
    for h in horizons:
      cols += [f"class_h{h}", f"hands_h{h}", f"hand_change_h{h}", f"foot_change_h{h}", f"gait_h{h}"]
    wr = csv.DictWriter(f, fieldnames=cols)
    wr.writeheader()
    for i, r in enumerate(chosen):
      c, v = r["world"], recorded["verdicts"][r["world"]]
      row = {"window": i, "clip": ev.meta[c]["clip"], "split": splits[c], "type": ev.meta[c]["type"],
             "kind": ev.meta[c]["kind"], "clip_pass": v["body_and_object_pose_pass"], "world": c, "step": r["step"],
             "ref_frame": int(win["m"][i]) - int(clip_start[c]), "on_track": r["on_track"]}  # fmt: skip
      for h in horizons:
        k = r["cls"][h]
        row |= {f"class_h{h}": CLASSES[k["class"]], f"hands_h{h}": HANDS[k["hands"]], f"hand_change_h{h}": k["hand_change"],
                f"foot_change_h{h}": k["foot_change"], f"gait_h{h}": GAITS[k["gait"]]}  # fmt: skip
      wr.writerow(row)
  np.savez(
    out / "windows.npz",
    **{f"{key}_h{h}": np.array([r["cls"][h][key] for r in chosen]) for h in horizons for key in chosen[0]["cls"][hmax]},
    on_track=np.array([r["on_track"] for r in chosen]), world=np.array([r["world"] for r in chosen]),
    step=np.array([r["step"] for r in chosen]),
  )  # fmt: skip

  checks = {"record": recorded["checks"], "cells": cell_counts, "candidates": len(rows), "windows": n}

  # Consistency: the per-term scorer against the representation's own reward, and the
  # env's reward on the recorded steps (its derived quantities lag one substep).
  with torch.no_grad():
    sl = slice(0, min(n, 256))
    L = hmax
    full = win["base_full"][sl]
    B = full.shape[0]
    rep_n, aux_n, joint_n = scorer.states(full.reshape(B * L, -1))
    acts = win["base_actions"][sl]
    last = torch.cat([win["prev_action"][sl, None], acts[:, :-1]], 1).reshape(B * L, -1)
    m = (win["m"][sl, None] + torch.arange(L, device=device)).reshape(-1)
    terms, _ = scorer.step(rep_n, aux_n, joint_n, acts.reshape(B * L, -1), last, m)
    ref_r = scorer.reference_reward(rep_n, aux_n, joint_n, acts.reshape(B * L, -1), last, m)
    env_r = win["env_reward"][sl].reshape(-1)
    mine = terms.sum(-1)
    checks["terms_vs_representation_reward_max_abs"] = float((mine - ref_r).abs().max())
    checks["env_reward_vs_terms"] = {
      "mean_abs": float((mine - env_r).abs().mean()), "mean_env": float(env_r.mean()), "mean_terms": float(mine.mean()),
      "corr": float(torch.corrcoef(torch.stack([mine, env_r]))[0, 1]),
    }  # fmt: skip
  print(f"[check] reward terms {checks['terms_vs_representation_reward_max_abs']:.2e}, env {checks['env_reward_vs_terms']}", flush=True)
  return win, checks


def baseline(args, out, win, start, scorer, dyn, brancher, horizons, checks, sim_aux, nj, tot, t_start) -> None:
  """The recording's own scores, the WM's prediction errors of the policy's actions, and
  ``--replicas`` simulator replays of them (noise floor, restore check); fills ``checks``."""
  n, hmax, device = int(win["m"].shape[0]), max(horizons), win["m"].device
  # Baseline: the recording's own scores, WM prediction errors, replicas (noise / restore).
  with torch.no_grad():
    t_a, p_a = scorer.sim(win["base_full"], win["base_actions"], win["prev_action"], win["m"])
    J_rec = scorer.returns(t_a, p_a)
    J_wm_base, err = [], []
    for lo in range(0, n, 2048):
      s2 = slice(lo, lo + 2048)
      r, p, aux, qj = wm_rollout(dyn, scorer, {k: v[s2] for k, v in start.items()}, win["base_actions"][s2])
      J_wm_base.append(scorer.returns(r, p))
      sa = sim_aux[s2]
      err.append(torch.stack([
        (aux[..., :3] - sa[..., :3]).norm(dim=-1), (aux[..., 7:10] - sa[..., 7:10]).norm(dim=-1),
        (qj - joint_pos(win["base_full"][s2], nj)).pow(2).mean(-1).sqrt(),
      ], dim=-1))  # fmt: skip
    J_wm_base, err = torch.cat(J_wm_base), torch.cat(err)
  reps = []
  for lo in range(0, n, args.chunk):
    w = torch.arange(lo, min(lo + args.chunk, n), device=device).repeat_interleave(args.replicas)
    reps.append(brancher.run(w, win["base_actions"][w], prefix=True, states=True))
  J_rep = torch.cat([r["J"] for r in reps]).view(n, args.replicas, hmax, -1)
  rep_valid = torch.cat([r["valid"] for r in reps]).view(n, args.replicas)
  rep_states = torch.cat([r["states"] for r in reps]).view(n, args.replicas, hmax, -1)
  rec_states = torch.cat([sim_aux[..., :3], sim_aux[..., 7:10], joint_pos(win["base_full"], nj)], dim=-1)
  dev = torch.stack([
    (rep_states[..., :3] - rec_states[:, None, :, :3]).norm(dim=-1),
    (rep_states[..., 3:6] - rec_states[:, None, :, 3:6]).norm(dim=-1),
    (rep_states[..., 6:] - rec_states[:, None, :, 6:]).abs().amax(-1),
  ], dim=-1)  # fmt: skip
  pair = torch.stack([
    (rep_states[:, 0, :, :3] - rep_states[:, 1, :, :3]).norm(dim=-1),
    (rep_states[:, 0, :, 3:6] - rep_states[:, 1, :, 3:6]).norm(dim=-1),
    (rep_states[:, 0, :, 6:] - rep_states[:, 1, :, 6:]).abs().amax(-1),
  ], dim=-1)  # fmt: skip
  for h in horizons:
    jr = (J_rep[:, :, h - 1] * tot).sum(-1)
    ja = (J_rec[:, h - 1] * tot).sum(-1)
    checks[f"restore_h{h}"] = {
      "replica_sd_median": float(jr.std(1).median()), "rec_minus_replica_mean_abs_median": float((ja - jr.mean(1)).abs().median()),
      "root_dev_p95_m": float(dev[:, :, h - 1, 0].quantile(0.95)), "object_dev_p95_m": float(dev[:, :, h - 1, 1].quantile(0.95)),
      "joint_dev_p95_rad": float(dev[:, :, h - 1, 2].quantile(0.95)), "replicas_valid": float(rep_valid.float().mean()),
      "replica_pair_root_dev_p95_m": float(pair[:, h - 1, 0].quantile(0.95)),
      "replica_pair_object_dev_p95_m": float(pair[:, h - 1, 1].quantile(0.95)),
      "replica_pair_joint_dev_p95_rad": float(pair[:, h - 1, 2].quantile(0.95)),
    }  # fmt: skip
  write_checks(out, checks)
  save_npz(
    out / "baseline.npz", J_rec=J_rec.cpu().numpy(), J_wm=J_wm_base.cpu().numpy(), wm_err=err.cpu().numpy(),
    J_rep=J_rep.cpu().numpy(), rep_valid=rep_valid.cpu().numpy(), rep_dev=dev.cpu().numpy(),
    rep_changed=torch.cat([r["changed"] for r in reps]).view(n, args.replicas).cpu().numpy(),
  )  # fmt: skip
  print(f"[baseline] {time.time() - t_start:.0f} s; restore {[checks[f'restore_h{h}'] for h in (horizons[0], hmax)]}", flush=True)


if __name__ == "__main__":
  main()
