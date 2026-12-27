"""The locomotion teacher: clip selection, environment, representation, evaluation."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.loco import KINDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi"))
import build_loco_library as lib  # noqa: E402

T = 200


def _root(vx=0.0, vy=0.0, yaw_rate=0.0):
  """Root path with a constant heading-frame velocity (m/s) and yaw rate (deg/s)."""
  yaw = np.radians(yaw_rate) * np.arange(T) / lib.FPS
  v = np.stack([vx * np.cos(yaw) - vy * np.sin(yaw), vx * np.sin(yaw) + vy * np.cos(yaw)], 1)
  pos = np.concatenate([np.cumsum(v, 0) / lib.FPS, np.full((T, 1), 0.76)], 1)
  quat = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], 1)
  return pos, quat


class TestSelection:
  @pytest.mark.parametrize(
    ("motion", "kind"),
    [({}, "stand"), ({"yaw_rate": 40}, "turn"), ({"vx": 0.8}, "forward"), ({"vx": -0.5}, "backward"),
     ({"vy": 0.6}, "side"), ({"vy": -0.6}, "side"), ({"vx": 0.5, "vy": 0.5}, "side"),
     ({"vx": 0.8, "yaw_rate": -30}, "curve"), ({"vx": 0.15}, None)],
  )  # fmt: skip
  def test_kind_from_the_root_path(self, motion, kind):
    assert lib.kind_of(lib.trajectory(*_root(**motion))) == kind

  def test_plain_names_only(self):
    for name in ("walk_ff_loop_360_002", "walk_sideway_090_stop_004", "idle_loop_003", "neutral_walk_180_R_001",
                 "walk_arc_cw_start_R_002", "turn_start_walk_0045_001"):  # fmt: skip
      assert lib.PLAIN.match(name), name
    for name in ("injured_torso_walk_ff_loop_001", "lift_crate_walk_ff_stop_001", "jog_ff_start_180_R_001",
                 "walk_180_wave_360_R_001", "walk_ff_loop_180_R_slow_001", "crouch_ff_start_001",
                 "walk_arc_cw_loop_R_wave_right_hand_270_R_turn_walk_270_R_003"):  # fmt: skip
      assert not lib.PLAIN.match(name), name

  def test_mirrored_take_has_the_same_performer(self):
    assert lib.performer("walk_ff_loop_360_002__A045_M") == lib.performer("walk_ff_loop_360_002__A045") == "A045"

  def test_pick_spreads_over_performers_and_stops_at_the_minutes(self):
    clips = [{"name": f"{p}{i}", "performer": p, "frames": 300} for p in "abcde" for i in range(20 if p == "a" else 4)]
    got = lib.pick(clips, 1.0, np.random.default_rng(0))  # 3000 frames: 10 clips
    assert len(got) == 10 and len({c["name"] for c in got}) == 10
    assert {p: sum(c["performer"] == p for c in got) for p in "abcde"} == dict.fromkeys("abcde", 2)


def make_loco_library(root: Path, lengths=(60, 45)) -> Path:
  """Two standing clips (the G1's bent-knee default pose) in the library's layout."""
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import KNEES_BENT_KEYFRAME

  from supermimic.hoi.assets import g1_hoi_spec

  joints = [j.name for j in g1_hoi_spec().joints if j.name != "floating_base_joint"]
  pose = [next((v for k, v in KNEES_BENT_KEYFRAME.joint_pos.items() if re.fullmatch(k, j)), 0.0) for j in joints]
  n = sum(lengths)
  (root / "loco").mkdir(parents=True)
  zeros3 = np.zeros((n, 3), np.float32)
  arrays = {
    "joint_pos": np.tile(np.asarray(pose, np.float32), (n, 1)), "joint_vel": np.zeros((n, 29), np.float32),
    "root_pos_w": zeros3 + np.asarray(KNEES_BENT_KEYFRAME.pos, np.float32), "root_lin_vel_w": zeros3,
    "root_ang_vel_w": zeros3, "root_quat_w": np.tile(np.asarray([1, 0, 0, 0], np.float32), (n, 1)),
  }  # fmt: skip
  for k, v in arrays.items():
    np.save(root / f"{k}.npy", v)
  np.save(root / "motion_ends.npy", np.cumsum(lengths))
  names = [f"stand_{i}" for i in range(len(lengths))]
  (root / "motion_names.json").write_text(json.dumps(names))
  (root / "joint_names.json").write_text(json.dumps(joints))
  (root / "loco" / "clips.json").write_text(json.dumps([{"name": x, "kind": "stand"} for x in names]))
  return root


class TestEnv:
  def test_robot_and_solver_are_the_hoi_teachers(self):
    from supermimic.hoi.env_cfg import configure_hoi_physics, hoi_env_cfg
    from supermimic.loco.env_cfg import is_loco_env, loco_env_cfg

    loco, hoi = loco_env_cfg(), hoi_env_cfg()
    for cfg in (loco, hoi):
      configure_hoi_physics(cfg, "hw3", action_contract="mjlab")
    assert is_loco_env(loco) and not is_loco_env(hoi)
    assert loco.sim == hoi.sim and loco.decimation == hoi.decimation
    assert loco.actions == hoi.actions
    assert loco.scene.entities["robot"].articulation == hoi.scene.entities["robot"].articulation
    assert loco.scene.entities["robot"].collisions == hoi.scene.entities["robot"].collisions
    motors = {k for k in hoi.events if k != "object_variant"}
    assert set(loco.events) == motors
    assert "object" not in loco.scene.entities and "anchor_drift" in loco.terminations

  def test_env_steps_and_evaluates(self, tmp_path):
    """One env per clip from its first frame; the imagined and simulated goals agree."""
    from supermimic.loco.command import clip_starts
    from supermimic.loco.env_cfg import loco_eval_env_cfg
    from supermimic.representations import create_representation
    from supermimic.scripts.train_utils import create_env
    from supermimic.tasks.task_spec import make_motion_task

    cfg = loco_eval_env_cfg(str(make_loco_library(tmp_path / "lib")), "hw3", "mjlab")
    env = create_env(cfg, 2, "cpu")
    raw = env.unwrapped
    cmd = raw.command_manager.get_term("motion")
    obs, _ = env.reset()
    assert clip_starts(cmd.motion.motion_ends).tolist() == [0, 60]
    assert cmd.time_steps.tolist() == [1, 61]  # mjlab's reset moves the command on by one frame
    default = raw.scene["robot"].data.default_joint_pos[0]
    rep = create_representation("loco_gencoord", obs["full_state"].shape[-1], 29, raw.step_dt, raw.cfg.decimation,
                                default, actor_obs_mode="rep_state")  # fmt: skip
    rep.bind(raw, None)
    task = make_motion_task(rep, obs["goal"].shape[-1])
    assert task.goal_dim == obs["goal"].shape[-1]  # the reference position is in
    goal = task.extract_training_goal(cmd.motion, cmd.time_steps, rep.extract_aux_state(obs["full_state"]))
    assert torch.allclose(goal, obs["goal"], atol=1e-4)
    done_at = {}
    for i in range(62):
      obs, _, dones, _ = env.step(torch.zeros(2, 29))
      for w in dones.nonzero().flatten().tolist():
        done_at.setdefault(w, i)
    assert done_at[1] == 43 and done_at[0] == 58  # each clip's last frame ends its episode
    env.close()

  def test_drift_ends_real_and_imagined_episodes_alike(self):
    from types import SimpleNamespace

    from supermimic.loco.env_cfg import DRIFT_LIMIT, bad_anchor_drift
    from supermimic.loco.representation import LocoGenCoordRepresentation

    ref = torch.tensor([[0.0, 0.0, 0.8]]).repeat(3, 1)
    root = ref + torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.3, 0.0], [0.4, 0.4, 0.0]])
    cmd = SimpleNamespace(anchor_pos_w=ref, robot_anchor_pos_w=root)
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
    real = bad_anchor_drift(env, "motion", DRIFT_LIMIT)
    aux = torch.cat([root, torch.tensor([[1.0, 0, 0, 0]]).repeat(3, 1)], -1).requires_grad_()
    err = LocoGenCoordRepresentation(29, torch.zeros(29)).extra_termination_errors(aux, ref, None, None)
    assert real.tolist() == (err[:, 0] > 1).tolist() == [False, False, True]
    err.sum().backward()
    assert torch.isfinite(aux.grad).all()  # also at zero drift


class TestScores:
  def _series(self, n=100, **last):
    from supermimic.loco.evaluate import DIAGNOSTICS

    s = {k: np.zeros(n) for k in (*DIAGNOSTICS, "pelvis_drop_m")}
    for k, v in last.items():
      s[k][-20:] = v
    return s

  def test_verdicts(self):
    from supermimic.loco.evaluate import score_clip

    good = score_clip(self._series(), 0.02, False)
    assert good["phc_pass"] and good["arrives"] and not good["fell"]
    off = score_clip(self._series(root_drift_m=0.2, body_err_m=0.2), 0.02, False)
    assert off["phc_pass"] and not off["arrives"] and not off["fell"]
    turned = score_clip(self._series(yaw_err_deg=20.0), 0.02, False)
    assert turned["phc_pass"] and not turned["arrives"]
    down = score_clip(self._series(pelvis_drop_m=0.5), 0.02, False)
    assert down["fell"] and not down["arrives"]
    assert not score_clip(self._series(), 0.02, True)["phc_pass"]

  def test_summary_groups_by_kind(self):
    from supermimic.loco.evaluate import score_clip, summarize

    clips = [{"kind": k, **score_clip(self._series(root_drift_m=0.2 * (k == "turn")), 0.02, False)} for k in KINDS]
    out = summarize(clips)
    assert out["turn/arrives_rate"] == 0 and out["forward/arrives_rate"] == 1
    assert out["all/arrives_rate"] == pytest.approx(5 / 6)

  def test_yaw_error_wraps(self):
    from supermimic.loco.evaluate import yaw_error_deg

    def q(deg):
      a = np.radians(deg) / 2
      return torch.tensor([[np.cos(a), 0, 0, np.sin(a)]], dtype=torch.float32)

    assert yaw_error_deg(q(175), q(-175)).item() == pytest.approx(10, abs=1e-2)
