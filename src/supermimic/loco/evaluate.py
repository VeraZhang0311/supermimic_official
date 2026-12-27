"""Protected evaluation of the locomotion teacher, in the training process.

As ``supermimic.hoi.evaluate``: a second env plays every held-out clip once (world i,
clip i, from its first frame) with the EMA actor, nominal physics, no reset noise and
no early termination. Each clip gets:

  phc_pass  the mean distance of the robot's bodies to the reference is <= 0.5 m in
            every frame
  arrives   it ends within 0.1 m and 10 degrees (heading) of the reference, not fallen
  fell      the pelvis stays > 0.3 m below the reference's for 0.3 s

plus mean / max / final of the diagnostics. ``run()`` returns ``Eval/<group>/<stat>``
for W&B, groups ``all`` and each clip kind, and a per-clip table.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic.hoi.evaluate import BODY_FAIL_M, FALL_DROP_M, FALL_S, SATURATION, _runs_at_least
from supermimic.loco.command import clip_starts
from supermimic.loco.env_cfg import loco_eval_env_cfg

if TYPE_CHECKING:
  from supermimic.runners.supermimic_runner import SuperMimicRunner

ARRIVE_M, ARRIVE_DEG = 0.1, 10.0
DIAGNOSTICS = ("body_err_m", "root_drift_m", "yaw_err_deg", "joint_rmse_rad", "action_saturation")
PASS_KEYS = ("phc_pass", "arrives", "fell")


def yaw_error_deg(q: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
  """|heading difference| of two wxyz quaternions, degrees."""

  def yaw(x):
    w, i, j, k = x.unbind(-1)
    return torch.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))

  d = yaw(q) - yaw(ref)
  return torch.rad2deg(torch.atan2(torch.sin(d), torch.cos(d)).abs())


def score_clip(series: dict[str, np.ndarray], dt: float, diverged: bool) -> dict:
  """Verdicts and diagnostics of one clip from its per-frame series (valid frames only):
  DIAGNOSTICS plus ``pelvis_drop_m``."""
  fell = diverged or (
    _runs_at_least(series["pelvis_drop_m"] > FALL_DROP_M, int(math.ceil(FALL_S / dt - 1e-9))) is not None
  )
  at_end = series["root_drift_m"][-1] <= ARRIVE_M and series["yaw_err_deg"][-1] <= ARRIVE_DEG
  out = {
    "phc_pass": bool((series["body_err_m"] <= BODY_FAIL_M).all()) and not diverged,
    "arrives": bool(at_end) and not fell,
    "fell": bool(fell),
    "seconds": len(series["body_err_m"]) * dt,
  }
  for name in DIAGNOSTICS:
    x = series[name]
    out |= {f"{name}/mean": float(x.mean()), f"{name}/max": float(x.max()), f"{name}/final": float(x[-1])}
  return out


def summarize(clips: list[dict]) -> dict[str, float]:
  """``<group>/<stat>`` over all clips and over each kind."""
  groups: dict[str, list[dict]] = {"all": clips}
  for c in clips:
    groups.setdefault(c["kind"], []).append(c)
  out: dict[str, float] = {}
  for g, cs in groups.items():
    out[f"{g}/clips"] = float(len(cs))
    for k in PASS_KEYS:
      out[f"{g}/{k}_rate"] = float(np.mean([c[k] for c in cs]))
    for name in DIAGNOSTICS:
      for s in ("mean", "max", "final"):
        out[f"{g}/{name}/{s}"] = float(np.mean([c[f"{name}/{s}"] for c in cs]))
  return out


class LocoEvaluator:
  """Plays the held-out library with the runner's EMA actor; see the module doc."""

  def __init__(self, runner: SuperMimicRunner, library: str):
    from supermimic.representations import create_representation
    from supermimic.scripts.train_utils import create_env
    from supermimic.tasks.task_spec import make_motion_task

    self.runner = runner
    self.meta = json.loads((Path(library) / "loco" / "clips.json").read_text())
    device, rcfg = runner.device, runner.cfg
    # The eval env seeds the global RNGs; keep the training run's streams as they were.
    py_state, np_state = random.getstate(), np.random.get_state()
    cuda = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
      cfg = loco_eval_env_cfg(library, rcfg.hoi_physics, rcfg.hoi_action_contract or rcfg.hoi_physics)
      self.env = create_env(cfg, len(self.meta), device)
    random.setstate(py_state)
    np.random.set_state(np_state)
    raw = self.env.unwrapped
    self.cmd = raw.command_manager.get_term("motion")
    obs, _ = self.env.reset()
    robot = raw.scene["robot"]
    self.rep = create_representation(
      rcfg.representation, obs["full_state"].shape[-1], self.env.num_actions, raw.step_dt, raw.cfg.decimation,
      robot.data.default_joint_pos[0].to(device), actor_obs_mode=rcfg.actor_obs,
    ).to(device)
    self.rep.bind(raw, runner._sim_context)
    self.task = make_motion_task(self.rep, runner._num_goals)
    ix = robot.indexing
    self.fk = ForwardKinematics(
      raw.sim.mj_model, ix.body_ids, ix.joint_q_adr, torch.arange(len(robot.body_names)), device=device
    )
    limits = raw.sim.mj_model.actuator_forcerange[ix.ctrl_ids.cpu().numpy()]
    self.force_limit = torch.as_tensor(np.abs(limits).max(-1), dtype=torch.float32, device=device)
    ends = self.cmd.motion.motion_ends
    self.max_steps = int((ends - clip_starts(ends)).max()) + 2

  @torch.inference_mode()
  def run(self) -> dict:
    """Play every clip once; ``Eval/...`` scalars plus the per-clip table."""
    import wandb

    from supermimic.tasks.task_spec import build_actor_obs_td

    env, raw, cmd, rep = self.env, self.env.unwrapped, self.cmd, self.rep
    learner = self.runner.policy_learner
    ema = getattr(learner, "ema_actor", None)
    actor = learner.actor if ema is None else ema
    actor.eval()
    obs, _ = env.reset()
    active = torch.ones(env.num_envs, dtype=torch.bool, device=raw.device)
    diverged = torch.zeros_like(active)
    rec: dict[str, list[torch.Tensor]] = {k: [] for k in (*DIAGNOSTICS, "pelvis_drop_m", "valid")}
    for _ in range(self.max_steps):
      if not bool(active.any()):
        break
      full = obs["full_state"]
      # The frame this step's reward compares the robot with; the command moves on after it.
      frames = cmd.time_steps.clone()
      goal = self.task.extract_training_goal(cmd.motion, frames, rep.extract_aux_state(full))
      obs, _, dones, _ = env.step(actor(build_actor_obs_td({"motion": goal}, rep.represent(full).unsqueeze(1))))
      bad = raw.termination_manager.get_term("nonfinite_state").bool()
      diverged |= active & bad
      active &= ~dones.bool() & ~bad  # a world that just ended was already reset
      self._record(rec, active, frames)
    arrays = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}  # (T, N)
    valid = arrays.pop("valid")
    clips = []
    for c, meta in enumerate(self.meta):
      m = valid[:, c]
      series = {k: v[m, c] if m.any() else np.full(1, np.inf) for k, v in arrays.items()}
      row = {"clip": meta["name"], "kind": meta["kind"]}
      clips.append(row | score_clip(series, self.env.unwrapped.step_dt, bool(diverged[c])))
    self.last_clips = clips
    cols = list(clips[0])
    out: dict = {f"Eval/{k}": v for k, v in summarize(clips).items()}
    out["Eval/clips_table"] = wandb.Table(columns=cols, data=[[c[k] for k in cols] for c in clips])
    return out

  def _record(self, rec: dict[str, list[torch.Tensor]], valid: torch.Tensor, t: torch.Tensor) -> None:
    raw, motion = self.env.unwrapped, self.cmd.motion
    robot = raw.scene["robot"].data
    q = motion.joint_pos[t]
    zeros3 = torch.zeros_like(motion.root_pos_w[t])
    ref_pos, ref_quat, _, _ = self.fk(motion.root_pos_w[t], motion.root_quat_w[t], q, zeros3, zeros3, torch.zeros_like(q))
    err = robot.body_link_pos_w - raw.scene.env_origins[:, None, :] - ref_pos
    rec["body_err_m"].append(err.norm(dim=-1).mean(-1))
    rec["root_drift_m"].append(err[:, 0, :2].norm(dim=-1))
    rec["pelvis_drop_m"].append(-err[:, 0, 2])
    rec["yaw_err_deg"].append(yaw_error_deg(robot.body_link_quat_w[:, 0], ref_quat[:, 0]))
    rec["joint_rmse_rad"].append((robot.joint_pos - q).pow(2).mean(-1).sqrt())
    saturated = robot.actuator_force.abs() >= SATURATION * self.force_limit
    rec["action_saturation"].append(saturated.float().mean(-1))
    rec["valid"].append(valid.clone())

  @staticmethod
  def headline(row: dict) -> str:
    r = {k: row[f"Eval/all/{k}"] for k in ("phc_pass_rate", "arrives_rate", "fell_rate", "body_err_m/mean", "root_drift_m/final")}
    return (
      f"pass rate body {r['phc_pass_rate']:.2f}, arrives {r['arrives_rate']:.2f}, fell {r['fell_rate']:.2f}, "
      f"body err {r['body_err_m/mean']:.3f} m, end drift {r['root_drift_m/final']:.3f} m"
    )
