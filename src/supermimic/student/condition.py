"""The student's inputs on the Supermimic HOI env: ProtoMotions' three modes and an
object-only mode.

Port of ``protomotions/envs/hoi/multimodal_keyframe_condition.py`` (variant v3,
arm E) onto Supermimic's reference library, sampled at integer frames (50 Hz).

Modes, drawn per episode with ``mode_probabilities`` (default dense / vr3pt / planner /
object = 0 / 0.1 / 0 / 0.9, the contact student; objgoal was 0 / 0.2 / 0.4 / 0.4, the 27k
student 0.4 / 0.2 / 0.4 / -, ProtoMotions 0.3 / 0.3 / 0.4 / -; the replay draws its update
batches with the same quotas):

  0 dense    reduced64 whole-body reference at the seven standard slots
             (1, 2, 5, 7, 12, 18, 25 frames ahead)
  1 vr3pt    head + both hands, position + rotation, at the seven standard slots
  2 planner  one countdown keyframe at a deadline drawn by ``keyframe_rule``
             (v3 ``ultra_speed_dense``: 1-2 s while the reference object moves
             slower than 0.2 m/s, else 0.5-1 s; capped at the clip's last frame),
             from the same reference frame: the pelvis (root waypoint slot 0),
             both hands and both feet (cartesian slot 0; rotation with p = 0.5
             per episode) and the object pose. Root / hands+feet / object are each
             visible with p = 0.8 per episode (at least one). When the deadline is
             reached a new one is drawn, whether or not the robot got there. The H
             keyframes shown before the current one (newest first) stay visible as
             past keyframes at time = deadline - now <= 0 (root waypoint slots
             1..H, cartesian slots 1..H, past object tokens).
  3 object   no robot reference at all: the reference object pose at the
             ``object_goal_frames`` ahead (1, 5, 10, 15, 25, 40, 50, 75, 100, 150 frames,
             0.02-3 s), re-read every step and clamped to the clip's last frame like
             the dense slots.

Evaluation can gate the planner's keyframes on completion (``KeyframeGate``): a
keyframe missed at its deadline is held and the reference clock goes back, instead
of the next one coming regardless.

Contact hints (a model with ``contact_limbs``, object mode only): ``ContactLabels``
of the library say per frame and limb when the next contact comes (an onset bin) and
where. Every ``hint_window_s`` from the episode start a hint is decided per limb and
then held: shown with probability rho (an episode-level ``hint_levels`` draw) when a
contact comes within the bins, as the point of the world's surface point set nearest
the contact (``hint_jitter_probability``: the bin one off and the point another within
``hint_jitter_m``); the observation carries the hint's age. Evaluation forces the hints
(``hints``): "none", "oracle" (every hint, exact), "mirror" (the oracle's, each limb's
given to its counterpart) or "external" (set by the caller at the decisions, e.g. the
student's proposer, ``set_hints``). The labels now (bin and object-frame point per limb)
ride along for the proposer's loss.

All modes: the proprio history (10 frames) and the sensed object pose history
(10 frames) with student-only sensor noise, and the object's 128 local surface
points. Every pose is in the current torso heading frame with the current torso
as origin. In training (``noise``) each episode also takes one of the variant's
``shape_groups`` precomputed FPS point sets at random and adds per-point uniform
noise of ``shape_noise`` m; evaluation uses set 0 (the deterministic FPS) clean.

Depth students (``object_repr = "depth"``, the deployable student of 2026-12-22): no
object pose, mesh point set or hint. The object enters as the head camera sees it
(``perception.HeadCamera``: visible surface points, noise, 30 Hz frames, latency), the
newest frame and the few before it, all moved into the current torso heading frame by
the robot's own motion. The object mode's goal is a cloud (``goal.GoalClouds``,
2026-12-27): a snapshot of the object points seen when the goal is issued and where
those points should end up, both fixed in the odometry frame, no object tracking. Per
episode the goal is, with ``sparse_goal_probability``, sparse: one goal in slot 0 with
its remaining time, the clip's last frame with ``final_goal_probability``, else
``sparse_goal_s`` ahead, and the next goal (with a new snapshot) when it is reached; or
dense (training aid): the one snapshot of the episode's start at the
``object_goal_frames`` as before. With ``goal_orientation_probability`` per episode the
goal has the reference orientation, else the cloud is a single place. In training every
goal carries the upper system's error (``DepthCfg.goal_shift``, ``goal_turn``). Modes
dense / vr3pt / object (planner has no depth form).

Frames: at a decision, ``cmd.time_steps`` is the reference frame the next state
is scored against (mjlab advances it right after writing a reset state), so the
current state belongs to frame ``time_steps - 1`` and slot ``s`` reads frame
``time_steps - 1 + s``, clamped to the clip's last frame (its time stays
``s * dt``, as in ProtoMotions, where past-the-end targets hold the endpoint).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
  yaw_quat,
)
from tensordict import TensorDict

from supermimic.hoi.physics_hw3 import MID360
from supermimic.student import model as M
from supermimic.student.contact import MIRROR, ContactLabelCfg, library_contact_labels
from supermimic.student.goal import GoalClouds
from supermimic.student.perception import DepthCfg, HeadCamera

if TYPE_CHECKING:
  from collections.abc import Callable

  from mjlab.envs import ManagerBasedRlEnv

MODES = ("dense", "vr3pt", "planner", "object")
DENSE, VR3PT, PLANNER, OBJECT = range(4)
MODE_PROBABILITIES = (0.0, 0.20, 0.0, 0.80)  # the depth student (user, 2026-12-22); contact 0 / 0.1 / 0 / 0.9, objgoal 0 / 0.2 / 0.4 / 0.4
HINT_LEVELS = (0.0, 0.5, 1.0)
HINT_LEVEL_PROBABILITIES = (0.4, 0.2, 0.4)  # hint-free / half / all (blueprint v2, 2026-12-15)
HINT_SOURCES = ("none", "oracle", "mirror", "external")
GOAL_STYLES = ("dense", "sparse", "final")
"""Object goals of depth students; "final" (evaluation): one goal, the clip's last frame."""
STANDARD_STEPS = (1, 2, 5, 7, 12, 18, 25)
OBJECT_GOAL_FRAMES = (1, 5, 10, 15, 25, 40, 50, 75, 100, 150)  # 0.02 ... 3 s at 50 Hz (user, 2026-12-09)
SHAPE_GROUPS = 32  # precomputed FPS point sets per object variant
SHAPE_NOISE = 0.005  # m, per-point uniform noise on the training point sets
VISIBILITY_PROBABILITY = 0.8  # root, hands (+feet), object; per planner episode
HAND_ROTATION_PROBABILITY = 0.5
SPEED_THRESHOLD = 0.2  # m/s of the reference object when a keyframe is drawn
KEYFRAME_RULES = {  # (slow range, moving range) in seconds
  "uniform": ((1.0, 4.0), (1.0, 4.0)),
  "ultra_speed": ((2.0, 4.0), (1.0, 2.0)),
  "ultra_speed_dense": ((1.0, 2.0), (0.5, 1.0)),
}
OBJECT_NOISE = {"frame_pos": 0.005, "frame_rot": 0.02, "episode_pos": 0.01, "episode_rot": 0.03}
PROPRIO_NOISE = {"gyro": 0.2, "joint_pos": 0.01, "joint_vel": 0.5, "gravity": 0.05}

# Virtual bodies appended to the robot's 30: (name, parent body, offset in the parent frame).
HEAD_OFFSET = tuple(MID360["pos"])  # the G1 head (hw3's lidar frame) on torso_link
HAND_OFFSET = (0.12, 0.0, 0.0)  # ProtoMotions' rubber_hand on wrist_yaw_link
VIRTUAL_BODIES = (
  ("head", "torso_link", HEAD_OFFSET),
  ("left_hand", "left_wrist_yaw_link", HAND_OFFSET),
  ("right_hand", "right_wrist_yaw_link", HAND_OFFSET),
)
ANCHOR_BODY = "torso_link"
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
CART_CANDIDATES = ("head", "left_hand", "right_hand", *FOOT_BODIES)
"""The only bodies any mode shows; the replay keeps the grid of these alone."""


@dataclass
class StudentInputsCfg:
  mode_probabilities: tuple[float, ...] = MODE_PROBABILITIES
  """Per ``MODES``; a saved three-mode config reads as object 0."""
  keyframe_rule: str = "ultra_speed_dense"
  keyframe_history: int = 2
  keyframe_feet: bool = True
  object_goal_frames: tuple[int, ...] = OBJECT_GOAL_FRAMES
  """Object mode: frames ahead of the current one whose reference object pose is shown."""
  noise: bool = True
  """Student-only sensor noise (proprio and object pose) and shape augmentation (a random
  point set of ``shape_groups``, ``shape_noise``); off in evaluation."""
  shape_groups: int = SHAPE_GROUPS
  shape_noise: float = SHAPE_NOISE
  hint_levels: tuple[float, ...] = HINT_LEVELS
  hint_level_probabilities: tuple[float, ...] = HINT_LEVEL_PROBABILITIES
  """Object-mode episodes draw a hint level rho with these probabilities."""
  hint_window_s: float = 0.5
  """Hints are decided at this interval from the episode start and held in between."""
  hint_jitter_probability: float = 0.3
  hint_jitter_m: float = 0.03
  contact: ContactLabelCfg = field(default_factory=ContactLabelCfg)
  depth: DepthCfg = field(default_factory=DepthCfg)
  """The head camera and the goal noise of depth students."""
  sparse_goal_probability: float = 0.7
  """Depth students' object-mode episodes with one countdown goal instead of the dense ten."""
  final_goal_probability: float = 0.5
  """Sparse goals at the clip's last frame, however far; the others ``sparse_goal_s`` ahead."""
  sparse_goal_s: tuple[float, float] = (1.0, 3.0)
  goal_orientation_probability: float = 0.5
  """Depth students' object-mode episodes whose goals show the orientation."""

  def __post_init__(self):  # a saved config (asdict) gives the nested ones as dicts
    if isinstance(self.contact, dict):
      self.contact = ContactLabelCfg(**self.contact)
    if isinstance(self.depth, dict):
      self.depth = DepthCfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in self.depth.items()})


def mode_probabilities(cfg: StudentInputsCfg) -> tuple[float, ...]:
  """``cfg.mode_probabilities`` over all ``MODES`` (missing trailing modes are 0)."""
  probs = tuple(float(p) for p in cfg.mode_probabilities)
  if len(probs) > len(MODES) or any(p < 0 for p in probs) or not sum(probs) > 0:
    raise ValueError(f"mode_probabilities {probs} must be non-negative over {MODES}")
  return probs + (0.0,) * (len(MODES) - len(probs))


def trained_modes(cfg: StudentInputsCfg) -> list[int]:
  """The modes drawn with a positive probability."""
  return [m for m, p in enumerate(mode_probabilities(cfg)) if p > 0]


@dataclass
class KeyframeGate:
  """Evaluation only (planner worlds): advance a keyframe when it is reached.

  At its deadline a keyframe counts as reached when the robot's worse hand (the
  virtual hand bodies) is within ``hand_m`` of the keyframe's hands and the object
  within ``object_m`` of the keyframe's object position. A missed keyframe is held
  up to ``max_holds`` times: the reference clock goes back ``rewind_s`` (not before
  the newest past keyframe or the episode's start) and the countdown runs again, so
  every input stays of the kind the student saw in training. After that the next
  keyframe comes as without a gate. ``max_holds = 0`` only measures. The final
  keyframe (the clip's last frame) is checked one frame early, at the last decision
  before motion_end. Scoring follows the rewound clock.
  """

  hand_m: float = 0.15
  object_m: float = 0.15
  rewind_s: float = 1.0
  max_holds: int = 3


GATE_STATS = ("checked", "first", "reached", "holds", "final_seen", "completed")
"""Per world: keyframes settled (reached, or out of holds), reached at the first
deadline, reached at all, holds, whether the final keyframe was settled, and reached."""


class GateState:
  """Per-world counters of ``KeyframeGate``."""

  def __init__(self, n: int, max_holds: int, device):
    self.max_holds = max_holds
    self.tries = torch.zeros(n, dtype=torch.long, device=device)
    self.stats = {k: torch.zeros(n, dtype=torch.long, device=device) for k in GATE_STATS}

  def reset(self, ids: torch.Tensor) -> None:
    self.tries[ids] = 0
    for v in self.stats.values():
      v[ids] = 0

  def update(self, ids: torch.Tensor, reached: torch.Tensor, final: torch.Tensor) -> torch.Tensor:
    """Count the deadline checks of worlds ``ids``; returns which of them hold."""
    s, tries = self.stats, self.tries[ids]
    hold = ~reached & (tries < self.max_holds)
    settled = ~hold
    s["checked"][ids] += settled.long()
    s["reached"][ids] += reached.long()
    s["first"][ids] += (reached & (tries == 0)).long()
    s["holds"][ids] += hold.long()
    s["final_seen"][ids] |= (final & settled).long()
    s["completed"][ids] |= (final & reached).long()
    self.tries[ids] = torch.where(hold, tries + 1, 0)
    return hold


def rewind_target(
  deadline: torch.Tensor, newest_past: torch.Tensor, past_valid: torch.Tensor, start: torch.Tensor, frames: int
) -> torch.Tensor:
  """The frame a held keyframe's countdown restarts from: ``frames`` before the
  deadline, but not before the newest past keyframe (or, without one, the episode's start)."""
  return torch.maximum(deadline - frames, torch.where(past_valid, newest_past, start))


def rot6(q: torch.Tensor) -> torch.Tensor:
  """ProtoMotions' tan-norm 6D rotation: the rotated x and z axes (wxyz input)."""
  m = matrix_from_quat(q)
  return torch.cat([m[..., :, 0], m[..., :, 2]], dim=-1)


def heading(q: torch.Tensor) -> torch.Tensor:
  """The yaw part of ``q`` (mjlab's ``yaw_quat`` views its input: make it contiguous)."""
  return yaw_quat(q.contiguous())


def heading_inverse(q: torch.Tensor) -> torch.Tensor:
  return quat_inv(heading(q))


def _expand(q: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
  """``q`` (N, 4) broadcast to ``like``'s leading dims (N, ..., 4)."""
  return q.view(q.shape[0], *([1] * (like.dim() - 2)), 4).expand(*like.shape[:-1], 4)


def local_points(hinv: torch.Tensor, origin: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
  """Positions (N, ..., 3) relative to ``origin`` (N, 3) in the heading frame ``hinv``."""
  rel = pos - origin.view(origin.shape[0], *([1] * (pos.dim() - 2)), 3)
  return quat_apply(_expand(hinv, rel), rel)


def pose9(hinv, origin, pos, quat) -> torch.Tensor:
  """Object pose (position 3 | rot6d 6) in the current torso heading frame."""
  return torch.cat([local_points(hinv, origin, pos), rot6(quat_mul(_expand(hinv, quat), quat))], dim=-1)


def root_payload(hinv, origin, pos, quat) -> torch.Tensor:
  """Target pelvis dx, dy, sin dyaw, cos dyaw in the current torso heading frame."""
  xy = local_points(hinv, origin, pos)[..., :2]
  rel = quat_mul(_expand(hinv, quat), heading(quat))
  yaw = 2 * torch.atan2(rel[..., 3], rel[..., 0])
  return torch.stack([xy[..., 0], xy[..., 1], torch.sin(yaw), torch.cos(yaw)], dim=-1)


def _uniform(shape, scale: float, gen: torch.Generator | None, device) -> torch.Tensor:
  return (torch.rand(shape, generator=gen, device=device) * 2 - 1) * scale


def position_noise(shape, scale: float, gen: torch.Generator, device) -> torch.Tensor:
  """``_uniform`` noise on the first three columns (point positions), none on the rest (normals)."""
  noise = _uniform(shape, scale, gen, device)
  noise[..., 3:] = 0.0
  return noise


def nearest_point(points: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
  """Index (N, L) of the point of ``points`` (N, P, 3) nearest each ``query`` (N, L, 3)."""
  return torch.cdist(query, points).argmin(-1)


def jitter_hints(
  points: torch.Tensor, index: torch.Tensor, bins: torch.Tensor, num_bins: int, radius: float,
  probability: float, gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Hints (N, L) perturbed with ``probability`` each: the bin one up or down (kept in
  ``[0, num_bins)``) and the point moved to another of ``points`` (N, P, 3) within
  ``radius`` of it, if there is one."""
  n, nl = index.shape
  dev = index.device
  hit = torch.rand(n, nl, generator=gen, device=dev) < probability
  step = torch.randint(2, (n, nl), generator=gen, device=dev) * 2 - 1
  new_bins = torch.where(hit, (bins + step).clamp(0, num_bins - 1), bins)
  at = torch.gather(points, 1, index[..., None].expand(-1, -1, 3))
  d = torch.cdist(at, points)  # (N, L, P)
  near = (d <= radius) & (d > 0)
  score = torch.rand(d.shape, generator=gen, device=dev) * near
  other = score.argmax(-1)
  new_index = torch.where(hit & near.any(-1), other, index)
  return new_index, new_bins


def _rotvec_quat(v: torch.Tensor) -> torch.Tensor:
  angle = v.norm(dim=-1)
  axis = v / angle.clamp_min(1e-12).unsqueeze(-1)
  return quat_from_angle_axis(angle, axis)


class StudentInputs:
  """Per-world mode / keyframe / sensor state and the student's observation.

  ``observe()`` is called once per control step, before the action. Worlds whose
  episode just started (``episode_length_buf == 0``) draw a new mode first.
  ``forced_mode``, ``all_visible`` and ``gate`` serve the evaluation (clean inputs,
  every planner part visible with rotation, keyframes gated on completion);
  ``goal_style`` (``GOAL_STYLES``), ``goal_oriented`` and ``goal_turn`` (rad, an extra turn
  of the goals about the vertical) fix depth students' object goals. ``shape_points``
  is the bank of point sets (depth: the camera's candidate points, one set per variant);
  ``ray_fn`` replaces the camera's ray casting (tests).
  """

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    cfg: StudentInputsCfg,
    model_cfg: M.StudentModelCfg,
    shape_points: torch.Tensor,
    seed: int = 42,
    forced_mode: int | None = None,
    all_visible: bool = False,
    gate: KeyframeGate | None = None,
    hints: str | None = None,
    goal_style: str | None = None,
    goal_oriented: bool | None = None,
    goal_turn: float = 0.0,
    ray_fn: Callable | None = None,
  ):
    if cfg.keyframe_rule not in KEYFRAME_RULES:
      raise ValueError(f"keyframe_rule must be one of {sorted(KEYFRAME_RULES)}")
    if cfg.keyframe_history != model_cfg.keyframe_history or cfg.keyframe_history + 1 > model_cfg.num_times:
      raise ValueError("keyframe_history must match the model and fit its cartesian slots")
    if model_cfg.keyframe_history + 1 > model_cfg.num_waypoints:
      raise ValueError("past keyframes need root waypoint slots 1..H")
    self.env, self.cfg, self.mcfg = env, cfg, model_cfg
    self.device = env.device
    self.n = env.num_envs
    self.dt = env.step_dt
    self.cmd = env.command_manager.get_term("motion")
    self.motion, self.lib = self.cmd.motion, self.cmd.lib
    robot = env.scene["robot"]
    self.robot = robot
    names = list(robot.body_names)
    self.body_names = names + [v[0] for v in VIRTUAL_BODIES]
    if len(self.body_names) != model_cfg.num_bodies:
      raise ValueError(f"{len(self.body_names)} bodies, the model expects {model_cfg.num_bodies}")
    self.anchor = names.index(ANCHOR_BODY)
    self.virtual_parent = torch.tensor([names.index(p) for _, p, _ in VIRTUAL_BODIES], device=self.device)
    self.virtual_offset = torch.tensor([o for _, _, o in VIRTUAL_BODIES], dtype=torch.float32, device=self.device)
    self.head = self.body_names.index("head")
    self.hands = [self.body_names.index("left_hand"), self.body_names.index("right_hand")]
    self.feet = [self.body_names.index(b) for b in FOOT_BODIES] if cfg.keyframe_feet else []
    self.candidates = torch.tensor([self.body_names.index(b) for b in CART_CANDIDATES], device=self.device)
    ix = robot.indexing
    self.fk = ForwardKinematics(env.sim.mj_model, ix.body_ids, ix.joint_q_adr, torch.arange(len(names)), device=self.device)
    self.default_joint_pos = robot.data.default_joint_pos.to(self.device)
    self.standard = torch.tensor(STANDARD_STEPS, device=self.device)
    if len(STANDARD_STEPS) != model_cfg.num_times:
      raise ValueError("the model's num_times must be the seven standard slots")
    # (variants, groups, points, 3); a (variants, points, 3) tensor is one group.
    bank = shape_points if shape_points.dim() == 4 else shape_points[:, None]
    self.shape_bank = bank.to(self.device)
    self.probabilities = mode_probabilities(cfg)
    if forced_mode is not None and not 0 <= forced_mode < len(MODES):
      raise ValueError(f"forced_mode must index {MODES}")
    goals = model_cfg.object_goal_steps
    if goals and goals != len(cfg.object_goal_frames):
      raise ValueError(f"the model has {goals} object goal tokens, object_goal_frames {len(cfg.object_goal_frames)}")
    uses_object = forced_mode == OBJECT if forced_mode is not None else self.probabilities[OBJECT] > 0
    if uses_object and not goals:
      raise ValueError("object mode needs a model with object goal tokens (object_goal_steps)")
    self.goal_frames = torch.tensor(cfg.object_goal_frames, dtype=torch.long, device=self.device)
    self.forced_mode, self.all_visible = forced_mode, all_visible
    self.depth = model_cfg.depth
    if self.depth:
      planner = forced_mode == PLANNER if forced_mode is not None else self.probabilities[PLANNER] > 0
      if planner or model_cfg.contact_limbs:
        raise ValueError("depth students have no planner mode and no contact hints")
      if model_cfg.goal_points != cfg.depth.goal_points:
        raise ValueError(f"the model reads {model_cfg.goal_points} goal points, the inputs give {cfg.depth.goal_points}")
      self.camera = HeadCamera(env, cfg.depth, self.shape_bank[:, 0], cfg.noise, seed + 1, ray_fn)
      self.goals = GoalClouds(self.n, cfg.depth.goal_points, self.device)
    if goal_style is not None and goal_style not in GOAL_STYLES:
      raise ValueError(f"goal_style must be one of {GOAL_STYLES}")
    self.goal_style, self.goal_oriented, self.goal_turn = goal_style, goal_oriented, goal_turn
    self._goal_stats: dict[str, torch.Tensor] = {}
    self.gen = torch.Generator(device=self.device).manual_seed(seed)
    if hints is not None and hints not in HINT_SOURCES:
      raise ValueError(f"hints must be one of {HINT_SOURCES}")
    if len(cfg.hint_levels) != len(cfg.hint_level_probabilities):
      raise ValueError("hint_levels and hint_level_probabilities differ in length")
    self.hints = hints
    self.contact = None
    if model_cfg.contact_limbs:
      if self.shape_bank.shape[-1] != 6:
        raise ValueError("contact hints point into point sets with normals")
      self.contact = library_contact_labels(self.lib, self.motion, self.fk, names, self.dt, cfg.contact)
      self.window = max(1, round(cfg.hint_window_s / self.dt))

    n, dev, h = self.n, self.device, cfg.keyframe_history
    self.mode = torch.zeros(n, dtype=torch.long, device=dev)
    self.keep = torch.zeros(n, 3, dtype=torch.bool, device=dev)  # root, hands (+feet), object
    self.hand_rotation = torch.zeros(n, dtype=torch.bool, device=dev)
    self.deadline = torch.zeros(n, dtype=torch.long, device=dev)  # global frame
    self.past_deadline = torch.zeros(n, h, dtype=torch.long, device=dev)
    self.past_valid = torch.zeros(n, h, dtype=torch.bool, device=dev)
    self.live = torch.zeros(n, dtype=torch.bool, device=dev)
    self.episode_start = torch.zeros(n, dtype=torch.long, device=dev)  # global frame
    self.gate = gate
    self.gate_state = None if gate is None else GateState(n, gate.max_holds, dev)
    self.object_bias = torch.zeros(n, 6, device=dev)
    steps, dim = model_cfg.proprio_steps, model_cfg.proprio_dim
    self.proprio = torch.zeros(n, steps, dim, device=dev)
    self.proprio_noise = torch.zeros(n, steps, dim, device=dev)
    self.object_world = torch.zeros(n, model_cfg.object_history_steps, 7, device=dev)
    self.object_world[..., 3] = 1.0
    self.shape_group = torch.zeros(n, dtype=torch.long, device=dev)
    self.shape_offset = torch.zeros(n, *(self.shape_bank.shape[2:] if not self.depth else (1, 3)), device=dev)
    self.goal_sparse = torch.zeros(n, dtype=torch.bool, device=dev)
    self.goal_deadline = torch.zeros(n, dtype=torch.long, device=dev)  # global frame
    self.mode_draws = torch.zeros(len(MODES), dtype=torch.long, device=dev)
    nl = model_cfg.contact_limbs
    self.hint_level = torch.zeros(n, device=dev)
    self.hint_point = torch.zeros(n, nl, dtype=torch.long, device=dev)
    self.hint_bin = torch.zeros(n, nl, dtype=torch.long, device=dev)
    self.hint_shown = torch.zeros(n, nl, dtype=torch.bool, device=dev)
    self.hint_since = torch.zeros(n, dtype=torch.long, device=dev)  # episode step of the decision
    self.hint_due = torch.zeros(n, dtype=torch.bool, device=dev)

  # ------------------------------------------------------------------ episodes

  def _start_episodes(self, ids: torch.Tensor, t: torch.Tensor, clip_last: torch.Tensor) -> None:
    m, dev, gen = len(ids), self.device, self.gen
    if self.forced_mode is not None:
      modes = torch.full((m,), self.forced_mode, dtype=torch.long, device=dev)
    else:
      probs = torch.tensor(self.probabilities, dtype=torch.float32, device=dev)
      modes = torch.multinomial(probs, m, replacement=True, generator=gen)
    self.mode[ids] = modes
    self.mode_draws += torch.bincount(modes, minlength=len(MODES))
    keep = torch.rand(m, 3, generator=gen, device=dev) < VISIBILITY_PROBABILITY
    empty = ~keep.any(-1)
    forced = torch.randint(3, (m,), generator=gen, device=dev)
    keep[torch.arange(m, device=dev), forced] |= empty
    rotation = torch.rand(m, generator=gen, device=dev) < HAND_ROTATION_PROBABILITY
    if self.all_visible:
      keep[:], rotation[:] = True, True
    self.keep[ids], self.hand_rotation[ids] = keep, rotation
    if self.cfg.noise:
      self.object_bias[ids] = torch.cat(
        [_uniform((m, 3), OBJECT_NOISE["episode_pos"], gen, dev), _uniform((m, 3), OBJECT_NOISE["episode_rot"], gen, dev)],
        dim=-1,
      )
      if not self.depth:
        self.shape_group[ids] = torch.randint(self.shape_bank.shape[1], (m,), generator=gen, device=dev)
        self.shape_offset[ids] = position_noise((m, *self.shape_offset.shape[1:]), self.cfg.shape_noise, gen, dev)
    if self.depth:
      share = lambda p: torch.rand(m, generator=gen, device=dev) < p  # noqa: E731
      sparse, oriented = share(self.cfg.sparse_goal_probability), share(self.cfg.goal_orientation_probability)
      if self.goal_style is not None:
        sparse[:] = self.goal_style != "dense"
      if self.goal_oriented is not None:
        oriented[:] = self.goal_oriented
      self.goal_sparse[ids], self.goals.oriented[ids] = sparse, oriented
      self.goal_deadline[ids] = self._draw_goal_deadline(ids, t, clip_last)
    if self.contact is not None:
      if self.hints is None:
        probs = torch.tensor(self.cfg.hint_level_probabilities, dtype=torch.float32, device=dev)
        levels = torch.tensor(self.cfg.hint_levels, dtype=torch.float32, device=dev)
        self.hint_level[ids] = levels[torch.multinomial(probs, m, replacement=True, generator=gen)]
      else:
        self.hint_level[ids] = 0.0 if self.hints == "none" else 1.0
      self.hint_shown[ids] = False
    self.deadline[ids] = self._draw_deadline(ids, t, clip_last)
    self.past_valid[ids] = False
    self.past_deadline[ids] = 0
    self.live[ids] = True
    self.episode_start[ids] = t[ids]
    if self.gate_state is not None:
      self.gate_state.reset(ids)

  def _draw_deadline(self, ids: torch.Tensor, t: torch.Tensor, clip_last: torch.Tensor) -> torch.Tensor:
    slow_range, fast_range = KEYFRAME_RULES[self.cfg.keyframe_rule]
    u = torch.rand(len(ids), generator=self.gen, device=self.device)
    slow = self.lib.object_lin_vel_w[t[ids]].norm(dim=-1) < SPEED_THRESHOLD
    lo = torch.where(slow, slow_range[0], fast_range[0])
    hi = torch.where(slow, slow_range[1], fast_range[1])
    frames = torch.round((lo + (hi - lo) * u) / self.dt).long()
    return torch.minimum(t[ids] + frames, clip_last[ids])

  def _draw_goal_deadline(self, ids: torch.Tensor, t: torch.Tensor, clip_last: torch.Tensor) -> torch.Tensor:
    if self.goal_style == "final":
      return clip_last[ids]
    lo, hi = self.cfg.sparse_goal_s
    u = torch.rand(len(ids), generator=self.gen, device=self.device)
    frames = torch.round((lo + (hi - lo) * u) / self.dt).long()
    final = torch.rand(len(ids), generator=self.gen, device=self.device) < self.cfg.final_goal_probability
    return torch.where(final, clip_last[ids], torch.minimum(t[ids] + frames, clip_last[ids]))

  def _advance(self, t: torch.Tensor, clip_last: torch.Tensor) -> None:
    """Planner worlds past their deadline draw the next one; a replaced keyframe
    becomes the newest past one (a deadline capped at the clip end never moves).
    With a gate, a missed keyframe may be held instead (``KeyframeGate``)."""
    due = (self.mode == PLANNER) & (self.deadline <= t)
    if self.gate is not None:
      due = self._gate(due, t, clip_last)
    ids = torch.nonzero(due).flatten()
    if len(ids) == 0:
      return
    old = self.deadline[ids].clone()
    self.deadline[ids] = self._draw_deadline(ids, t, clip_last)
    h = self.cfg.keyframe_history
    if h:
      moved = self.live[ids] & (self.deadline[ids] > old)
      rows = ids[moved]
      self.past_deadline[rows] = torch.cat([old[moved, None], self.past_deadline[rows, :-1]], dim=1)
      self.past_valid[rows] = torch.cat([torch.ones_like(self.past_valid[rows, :1]), self.past_valid[rows, :-1]], dim=1)
    self.live[ids] = True

  def _gate(self, due: torch.Tensor, t: torch.Tensor, clip_last: torch.Tensor) -> torch.Tensor:
    """Check the keyframes at their deadline (the final one a frame early), hold the
    missed ones that have holds left by moving the reference clock back, and return
    the worlds that go on to their next keyframe."""
    planner = self.mode == PLANNER
    final = planner & (self.deadline >= clip_last) & (t + 1 >= clip_last) & (self.gate_state.stats["final_seen"] == 0)
    due = (due & (self.deadline < clip_last)) | final
    ids = torch.nonzero(due).flatten()
    if len(ids) == 0:
      return due
    hold = self.gate_state.update(ids, self._reached(ids), final[ids])
    held = ids[hold]
    if len(held):
      h = self.cfg.keyframe_history
      newest = self.past_deadline[held, 0] if h else self.episode_start[held]
      valid = self.past_valid[held, 0] if h else torch.zeros_like(held, dtype=torch.bool)
      frames = round(self.gate.rewind_s / self.dt)
      back = rewind_target(self.deadline[held], newest, valid, self.episode_start[held], frames)
      self.cmd.set_time_steps(held, back + 1)  # the current state now belongs to frame ``back``
    due[ids[hold]] = False
    due &= ~final  # the final keyframe has no next one
    return due

  def _reached(self, ids: torch.Tensor) -> torch.Tensor:
    """Whether worlds ``ids`` have their worse hand and the object within the gate's
    distances of the current keyframe."""
    d, origins = self.robot.data, self.env.scene.env_origins[ids]
    parent = self.virtual_parent[1:]  # the hands (VIRTUAL_BODIES: head, left hand, right hand)
    ppos = d.body_link_pos_w[ids][:, parent] - origins[:, None]
    pquat = d.body_link_quat_w[ids][:, parent]
    hands = ppos + quat_apply(pquat, self.virtual_offset[1:].expand_as(ppos))
    ref, _, _ = self._bodies(self.deadline[ids, None])
    hand_err = (hands - ref[:, 0, self.hands]).norm(dim=-1).amax(-1)
    obj = self.cmd.object.data.root_link_pos_w[ids] - origins
    obj_err = (obj - self.lib.object_pos_w[self.deadline[ids]]).norm(dim=-1)
    return (hand_err <= self.gate.hand_m) & (obj_err <= self.gate.object_m)

  # ------------------------------------------------------------------- sensing

  def _record_proprio(self, fresh: torch.Tensor) -> torch.Tensor:
    """Append this step's proprio frame; worlds that just reset start a new
    history (older frames zero). Returns the noised history (N, 10, 93)."""
    d = self.robot.data
    joint_pos = d.joint_pos + d.encoder_bias - self.default_joint_pos
    frame = torch.cat(
      [d.root_link_ang_vel_b, joint_pos, d.joint_vel, self.env.action_manager.action, d.projected_gravity_b], dim=-1
    )
    steps = self.mcfg.proprio_steps
    shifted = torch.cat([self.proprio[:, 1:], frame[:, None]], dim=1)
    started = torch.zeros_like(self.proprio)
    started[:, -1] = frame
    self.proprio = torch.where(fresh.view(-1, 1, 1), started, shifted)
    if not self.cfg.noise:
      return self.proprio.clone()
    n, gen, dev = self.n, self.gen, self.device
    sample = torch.cat(
      [
        _uniform((n, 1, 3), PROPRIO_NOISE["gyro"], gen, dev),
        _uniform((n, 1, 29), PROPRIO_NOISE["joint_pos"], gen, dev),
        _uniform((n, 1, 29), PROPRIO_NOISE["joint_vel"], gen, dev),
        torch.zeros(n, 1, 29, device=dev),
        _uniform((n, 1, 3), PROPRIO_NOISE["gravity"], gen, dev),
      ],
      dim=-1,
    )
    self.proprio_noise = torch.cat([self.proprio_noise[:, 1:], sample], dim=1)
    valid = torch.arange(steps, device=dev) >= steps - (self.env.episode_length_buf.clamp(max=steps - 1) + 1)[:, None]
    out = self.proprio.clone()
    noise = self.proprio_noise * valid.unsqueeze(-1)
    out[..., :61] += noise[..., :61]
    gravity = quat_apply(_rotvec_quat(noise[..., 90:93]), self.proprio[..., 90:93])
    out[..., 90:93] = torch.where(valid.unsqueeze(-1), gravity, self.proprio[..., 90:93])
    return out

  def _record_object(self, fresh: torch.Tensor) -> None:
    """Append this step's sensed object pose (env-local); a new episode fills the history with it."""
    obj = self.cmd.object.data
    pos = obj.root_link_pos_w - self.env.scene.env_origins
    quat = obj.root_link_quat_w
    if self.cfg.noise:
      n, gen, dev = self.n, self.gen, self.device
      pos = pos + self.object_bias[:, :3] + _uniform((n, 3), OBJECT_NOISE["frame_pos"], gen, dev)
      turn = self.object_bias[:, 3:] + _uniform((n, 3), OBJECT_NOISE["frame_rot"], gen, dev)
      quat = quat_mul(_rotvec_quat(turn), quat)
      quat = quat / quat.norm(dim=-1, keepdim=True)
    pose = torch.cat([pos, quat], dim=-1)
    steps = self.mcfg.object_history_steps
    shifted = torch.cat([self.object_world[:, 1:], pose[:, None]], dim=1)
    self.object_world = torch.where(fresh.view(-1, 1, 1), pose[:, None].expand(-1, steps, -1), shifted)

  # --------------------------------------------------------------- reference

  def _bodies(self, frames: torch.Tensor):
    """Reference pose and linear velocity of the 33 bodies at global ``frames`` (N, K)."""
    mo = self.motion
    pos, quat, lin, ang = self.fk(
      mo.root_pos_w[frames], mo.root_quat_w[frames], mo.joint_pos[frames],
      mo.root_lin_vel_w[frames], mo.root_ang_vel_w[frames], mo.joint_vel[frames],
    )  # fmt: skip
    parent = self.virtual_parent
    ppos, pquat, plin, pang = pos[..., parent, :], quat[..., parent, :], lin[..., parent, :], ang[..., parent, :]
    arm = quat_apply(pquat, self.virtual_offset.expand_as(ppos))
    vpos = ppos + arm
    vlin = plin + torch.cross(pang, arm, dim=-1)
    return torch.cat([pos, vpos], dim=-2), torch.cat([quat, pquat], dim=-2), torch.cat([lin, vlin], dim=-2)

  # ------------------------------------------------------------------- hints

  def _points(self) -> torch.Tensor:
    """Every world's surface point set as observed (N, P, 3 | 6)."""
    return self.shape_bank[self.cmd.world_variant, self.shape_group] + self.shape_offset

  def _hints(self, t: torch.Tensor, points: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decide the due hints (see the module doc) and return the hint and label inputs."""
    step = self.env.episode_length_buf
    label_bin, label_point = self.contact.at(t)
    nb = self.mcfg.contact_bins
    self.hint_due = (step % self.window == 0) & (self.mode == OBJECT)
    self.hint_shown &= (self.mode == OBJECT)[:, None]
    ids = torch.nonzero(self.hint_due).flatten()
    if len(ids) and self.hints != "external":
      gen, dev = self.gen, self.device
      pts = points[ids, :, :3]
      bins = label_bin[ids]
      index = nearest_point(pts, label_point[ids])
      shown = (torch.rand(bins.shape, generator=gen, device=dev) < self.hint_level[ids, None]) & (bins < nb)
      if self.hints is None:
        index, bins = jitter_hints(
          pts, index, bins, nb, self.cfg.hint_jitter_m, self.cfg.hint_jitter_probability, gen
        )  # fmt: skip
      if self.hints == "mirror":
        mirror = torch.tensor(MIRROR, device=dev)
        index, bins, shown = index[:, mirror], bins[:, mirror], shown[:, mirror]
      self._store_hints(ids, index, bins, shown)
    elif len(ids):
      self.hint_shown[ids] = False  # until the caller sets them
      self.hint_since[ids] = step[ids]
    age = (step - self.hint_since).float()[:, None] * self.dt
    return {
      M.HINT_POINT: self.hint_point.clone(),
      M.HINT_BIN: self.hint_bin.clone(),
      M.HINT_AGE: age.expand(-1, self.mcfg.contact_limbs).clone(),
      M.HINT_MASK: self.hint_shown.float(),
      M.LABEL_BIN: label_bin,
      M.LABEL_POINT: label_point,
    }

  def _store_hints(self, ids: torch.Tensor, index: torch.Tensor, bins: torch.Tensor, shown: torch.Tensor) -> None:
    self.hint_point[ids], self.hint_bin[ids], self.hint_shown[ids] = index, bins, shown
    self.hint_since[ids] = self.env.episode_length_buf[ids]

  def set_hints(self, td: TensorDict, ids: torch.Tensor, hints: dict[str, torch.Tensor]) -> None:
    """External hints (``hints="external"``) for worlds ``ids``, decided now: held like
    drawn ones, and written into this step's observation ``td``."""
    shown = hints[M.HINT_MASK] > 0.5
    self._store_hints(ids, hints[M.HINT_POINT], hints[M.HINT_BIN], shown)
    td[M.HINT_POINT][ids] = hints[M.HINT_POINT]
    td[M.HINT_BIN][ids] = hints[M.HINT_BIN]
    td[M.HINT_MASK][ids] = shown.float()
    td[M.HINT_AGE][ids] = 0.0

  # ----------------------------------------------------------------- observe

  @torch.no_grad()
  def observe(self) -> TensorDict:
    """The student's observation of every world (see the module doc)."""
    env, mcfg, dev = self.env, self.mcfg, self.device
    n, k, h = self.n, mcfg.num_times, self.cfg.keyframe_history
    t = self.cmd.time_steps - 1
    ends = self.motion.motion_ends
    clip_last = ends[torch.searchsorted(ends, t, right=True)] - 1
    fresh = env.episode_length_buf == 0
    started = torch.nonzero(fresh).flatten()
    if len(started):
      self._start_episodes(started, t, clip_last)
    self._advance(t, clip_last)
    t = self.cmd.time_steps - 1  # a gate may have moved the clock back
    planner = self.mode == PLANNER
    remaining = (self.deadline - t).clamp(min=0).float() * self.dt

    # Slot frames and times: the standard grid, or for planner worlds the deadline
    # (slot 0 and the unused slots) and the past keyframes (slots 1..H).
    frames = torch.minimum(t[:, None] + self.standard, clip_last[:, None])
    times = (self.standard.float() * self.dt).expand(n, k).clone()
    plan_frames = self.deadline[:, None].expand(n, k).clone()
    plan_times = remaining[:, None].expand(n, k).clone()
    if h:
      past_t = (self.past_deadline - t[:, None]).clamp(max=0).float() * self.dt
      plan_frames[:, 1 : 1 + h] = torch.where(self.past_valid, self.past_deadline, self.deadline[:, None])
      plan_times[:, 1 : 1 + h] = torch.where(self.past_valid, past_t, remaining[:, None])
    frames = torch.where(planner[:, None], plan_frames, frames)
    times = torch.where(planner[:, None], plan_times, times)

    d = self.robot.data
    origins = env.scene.env_origins
    torso_pos = d.body_link_pos_w[:, self.anchor] - origins
    torso_quat = d.body_link_quat_w[:, self.anchor]
    hinv = heading_inverse(torso_quat)

    body_pos, body_quat, body_lin = self._bodies(frames)  # (N, K, 33, .)
    hq = _expand(hinv, body_quat)
    cart = torch.cat(
      [local_points(hinv, torso_pos, body_pos), rot6(quat_mul(hq, body_quat)), quat_apply(_expand(hinv, body_lin), body_lin)],
      dim=-1,
    )
    ref_anchor = body_quat[:, :, self.anchor]
    dense = torch.cat(
      [
        rot6(quat_mul(_expand(quat_inv(torso_quat), ref_anchor), ref_anchor)),
        self.motion.joint_vel[frames],
        self.motion.joint_pos[frames],
      ],
      dim=-1,
    )

    dense_mask = (self.mode == DENSE).float()[:, None].expand(n, k).clone()
    cart_mask = torch.zeros(n, k, mcfg.num_bodies, 3, device=dev)
    vr = (self.mode == VR3PT).float()[:, None]
    for body in (self.head, *self.hands):
      cart_mask[:, :, body, :2] = vr[..., None]
    hands = (planner & self.keep[:, 1]).float()
    rot = hands * self.hand_rotation.float()
    past = (planner[:, None] & self.past_valid).float()
    for body in (*self.hands, *self.feet):
      cart_mask[:, 0, body, 0] = torch.maximum(cart_mask[:, 0, body, 0], hands)
      cart_mask[:, 0, body, 1] = torch.maximum(cart_mask[:, 0, body, 1], rot)
      if h:
        cart_mask[:, 1 : 1 + h, body, 0] = torch.maximum(cart_mask[:, 1 : 1 + h, body, 0], hands[:, None] * past)
        cart_mask[:, 1 : 1 + h, body, 1] = torch.maximum(cart_mask[:, 1 : 1 + h, body, 1], rot[:, None] * past)

    if self.depth:
      obs = {
        M.PROPRIO: self._record_proprio(fresh),
        M.DENSE: dense,
        M.DENSE_MASK: dense_mask,
        M.CART: cart,
        M.CART_MASK: cart_mask,
        M.COND_TIMES: times,
        M.MODE: self.mode.clone(),
      }
      obs.update(self._depth_inputs(t, clip_last, fresh, torso_pos, torso_quat, hinv))
      return TensorDict(obs, batch_size=[n], device=dev)

    # Root waypoints: slot 0 the deadline, slots 1..H the past keyframes (pelvis = body 0).
    w = mcfg.num_waypoints
    roots = root_payload(hinv, torso_pos, body_pos[:, : 1 + h, 0], body_quat[:, : 1 + h, 0])
    waypoints = torch.zeros(n, w, 4, device=dev)
    wp_times = torch.zeros(n, w, device=dev)
    wp_mask = torch.zeros(n, w, device=dev)
    keep_root = (planner & self.keep[:, 0]).float()
    waypoints[:, 0], wp_times[:, 0], wp_mask[:, 0] = roots[:, 0], remaining, keep_root
    if h:
      waypoints[:, 1 : 1 + h] = roots[:, 1:] * past[..., None]
      wp_times[:, 1 : 1 + h] = plan_times[:, 1 : 1 + h] * past
      wp_mask[:, 1 : 1 + h] = past * keep_root[:, None]

    # Object: sensed history, keyframe at the deadline, past keyframes.
    self._record_object(fresh)
    lib = self.lib
    keep_obj = (planner & self.keep[:, 2]).float()
    obs = {
      M.PROPRIO: self._record_proprio(fresh),
      M.DENSE: dense,
      M.DENSE_MASK: dense_mask,
      M.CART: cart,
      M.CART_MASK: cart_mask,
      M.COND_TIMES: times,
      M.WAYPOINTS: waypoints,
      M.WAYPOINT_TIMES: wp_times,
      M.WAYPOINT_MASK: wp_mask,
      M.OBJECT_HISTORY: pose9(hinv, torso_pos, self.object_world[..., :3], self.object_world[..., 3:]),
      M.KEYFRAME_OBJECT: pose9(hinv, torso_pos, lib.object_pos_w[self.deadline], lib.object_quat_w[self.deadline]),
      M.KEYFRAME_OBJECT_MASK: keep_obj[:, None],
      M.KEYFRAME_TIME: remaining[:, None],
      M.MODE: self.mode.clone(),
    }
    if h:
      pf = frames[:, 1 : 1 + h]
      obs[M.PAST_OBJECT] = pose9(hinv, torso_pos, lib.object_pos_w[pf], lib.object_quat_w[pf]) * past[..., None]
      obs[M.PAST_OBJECT_MASK] = past * keep_obj[:, None]
      obs[M.PAST_OBJECT_TIME] = plan_times[:, 1 : 1 + h] * past
    if mcfg.object_goal_steps:
      g = len(self.goal_frames)
      gf = torch.minimum(t[:, None] + self.goal_frames, clip_last[:, None])
      obs[M.OBJECT_GOAL] = pose9(hinv, torso_pos, lib.object_pos_w[gf], lib.object_quat_w[gf])
      obs[M.OBJECT_GOAL_TIMES] = (self.goal_frames.float() * self.dt).expand(n, g).clone()
      obs[M.OBJECT_GOAL_MASK] = (self.mode == OBJECT).float()[:, None].expand(n, g).clone()
    if mcfg.use_shape:
      obs[M.SHAPE] = self._points()
    if self.contact is not None:
      obs.update(self._hints(t, obs[M.SHAPE]))
    return TensorDict(obs, batch_size=[n], device=dev)

  def _depth_inputs(
    self, t: torch.Tensor, clip_last: torch.Tensor, fresh: torch.Tensor, torso_pos: torch.Tensor,
    torso_quat: torch.Tensor, hinv: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """The camera's frames and the object goals (module doc)."""
    n, dev = self.n, self.device
    step = self.env.episode_length_buf
    origins = self.env.scene.env_origins
    turn = heading(torso_quat)
    self.camera.capture(fresh, step)
    cam = self.camera.observe(step, torso_pos + origins, turn)

    # Sparse goals: the countdown goal reached draws the next one (none past the clip end).
    due = self.goal_sparse & (self.goal_deadline <= t) & (self.goal_deadline < clip_last)
    ids = torch.nonzero(due).flatten()
    if len(ids):
      self.goal_deadline[ids] = self._draw_goal_deadline(ids, t, clip_last)
    self._issue_goals(due | fresh, cam.pop("newest_age"), cam.pop("newest_pose"), cam, torso_pos, turn)

    g = len(self.goal_frames)
    dense_frames = torch.minimum(t[:, None] + self.goal_frames, clip_last[:, None])
    sparse = self.goal_sparse[:, None]
    frames = torch.where(sparse, self.goal_deadline[:, None].expand(n, g), dense_frames)
    first = torch.arange(g, device=dev) == 0
    remaining = (self.goal_deadline - t).clamp(min=0).float() * self.dt
    times = torch.where(sparse, torch.where(first, remaining[:, None], 0.0), self.goal_frames.float() * self.dt)
    shown = (self.mode == OBJECT)[:, None] & (~sparse | first)

    centre = self.camera.centre[self.cmd.world_variant]
    goal = self.goals.place(self.lib.object_pos_w[frames], self.lib.object_quat_w[frames], centre)
    valid = self.goals.valid & (self.mode == OBJECT)[:, None]
    here = local_points(hinv, torso_pos, goal) * (shown[..., None] & valid[:, None])[..., None]
    source = local_points(hinv, torso_pos, self.goals.points) * valid[..., None]
    self._count_goals(remaining)
    return {
      **cam,
      M.GOAL_CLOUD: here,
      M.GOAL_SOURCE: source,
      M.GOAL_CLOUD_MASK: valid.float(),
      M.OBJECT_GOAL_TIMES: times * shown,
      M.OBJECT_GOAL_MASK: shown.float(),
    }

  def _issue_goals(
    self, new: torch.Tensor, age: torch.Tensor, pose: torch.Tensor, cam: dict[str, torch.Tensor],
    torso_pos: torch.Tensor, turn: torch.Tensor,
  ) -> None:
    """Snapshots for the worlds with a ``new`` goal (and a new error of the upper system),
    and for those whose goal still waits for a first camera frame. ``age`` and ``pose``:
    of the newest frame of ``cam``, which is in the torso heading frame (``torso_pos``
    env-local, ``turn``)."""
    dc, gen, dev, q = self.cfg.depth, self.gen, self.device, self.cfg.depth.goal_points
    ids = torch.nonzero(new).flatten()
    if len(ids):
      self.goals.turn[ids] = self.goal_turn
      if self.cfg.noise:
        self.goals.shift[ids] = _uniform((len(ids), 3), dc.goal_shift, gen, dev)
        self.goals.turn[ids] += _uniform((len(ids),), dc.goal_turn, gen, dev)
    there = torch.isfinite(age)
    ids = torch.nonzero(new | (there & ~self.goals.seen)).flatten()
    if len(ids) == 0:
      return
    origins, obj = self.env.scene.env_origins[ids], self.cmd.object.data
    local = cam[M.CLOUD][ids, :q]
    points = torso_pos[ids, None] + quat_apply(_expand(turn[ids], local), local)
    valid = (cam[M.CLOUD_MASK][ids, :q] > 0.5) & there[ids, None]
    self.goals.issue(
      ids, points, valid, pose[ids, :3] - origins, pose[ids, 3:], obj.root_link_pos_w[ids] - origins,
      obj.root_link_quat_w[ids], self.camera.centre[self.cmd.world_variant[ids]],
    )  # fmt: skip

  def _count_goals(self, remaining: torch.Tensor) -> None:
    on = self.mode == OBJECT
    for key, value in (
      ("object", on), ("seen", on & self.goals.seen), ("oriented", on & self.goals.oriented & self.goals.seen),
      ("sparse", on & self.goal_sparse), ("left", remaining * (on & self.goal_sparse)),
    ):  # fmt: skip
      self._goal_stats[key] = self._goal_stats.get(key, torch.zeros((), device=self.device)) + value.sum().float()

  def pop_goal_stats(self) -> dict[str, float]:
    """Shares of the object-mode observations since the last call: goals from a camera frame,
    with an orientation to read, sparse; and the mean time left of the sparse ones (s)."""
    s, self._goal_stats = {k: float(v) for k, v in self._goal_stats.items()}, {}
    n = max(s.get("object", 0.0), 1.0)
    return {
      "goal/seen_share": s.get("seen", 0.0) / n,
      "goal/oriented_share": s.get("oriented", 0.0) / n,
      "goal/sparse_share": s.get("sparse", 0.0) / n,
      "goal/time_left_s": s.get("left", 0.0) / max(s.get("sparse", 0.0), 1.0),
    }


# ----------------------------------------------------------------- replay storage

VARIANT = "variant"
SHAPE_GROUP = "shape_group"


def compact(
  td: TensorDict, candidates: torch.Tensor, variant: torch.Tensor, shape_group: torch.Tensor | None = None
) -> TensorDict:
  """The replay's copy of an observation: the cartesian grid of the candidate bodies
  only (the others are never visible) and the object variant and point set instead of
  its points (their noise is drawn anew in ``expand``)."""
  out = {k: v for k, v in td.items() if k not in (M.CART, M.CART_MASK, M.SHAPE)}
  out[M.CART] = td[M.CART][:, :, candidates]
  out[M.CART_MASK] = td[M.CART_MASK][:, :, candidates]
  out[VARIANT] = variant
  out[SHAPE_GROUP] = torch.zeros_like(variant) if shape_group is None else shape_group
  return TensorDict(out, batch_size=td.batch_size, device=td.device)


def expand(
  td: TensorDict,
  candidates: torch.Tensor,
  num_bodies: int,
  shape_points: torch.Tensor | None,
  shape_noise: float = 0.0,
  generator: torch.Generator | None = None,
) -> TensorDict:
  """Inverse of ``compact``: zeros for the never-visible bodies, the variant's point set
  (``shape_points`` a bank (variants, groups, points, 3 | 6) or one set per variant) with
  fresh per-point uniform noise of ``shape_noise`` on the positions. The hints index the
  set, so their points stay those of the stored group."""
  b, k = td.batch_size[0], td[M.CART].shape[1]
  out = {key: v for key, v in td.items() if key not in (M.CART, M.CART_MASK, VARIANT, SHAPE_GROUP)}
  cart = td[M.CART].new_zeros(b, k, num_bodies, 12)
  mask = td[M.CART_MASK].new_zeros(b, k, num_bodies, 3)
  cart[:, :, candidates] = td[M.CART]
  mask[:, :, candidates] = td[M.CART_MASK]
  out[M.CART], out[M.CART_MASK] = cart, mask
  if shape_points is not None:
    bank = shape_points if shape_points.dim() == 4 else shape_points[:, None]
    group = td[SHAPE_GROUP] if SHAPE_GROUP in td.keys() else torch.zeros_like(td[VARIANT])
    points = bank[td[VARIANT], group]
    if shape_noise > 0:
      points = points + position_noise(points.shape, shape_noise, generator, points.device)
    out[M.SHAPE] = points
  return TensorDict(out, batch_size=td.batch_size, device=td.device)
