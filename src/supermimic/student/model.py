"""Flow-matching HOI student, ported from ProtoMotions ``hoi/keyframe_history``.

The network is the released v5 unified diffusion-policy transformer
(``protomotions/agents/diffusion_policy/unified_model.py``) with the multimodal
C root-waypoint family (``hoi_multimodal_noobject.py``) and the D/E object
family (``hoi_multimodal_keyframe.py``), trained here from scratch.

Condition encoder (one self-attention stack over all tokens, readout = the
current proprio token):

  proprio     10 frames x 93 (gyro 3 | q - q0 29 | dq 29 | previous action 29 |
              gravity 3), oldest to current, offsets -0.18..0 s; zero frames
              before the episode start are padded out
  dense       reduced64 reference (anchor rot6d relative to the current anchor
              6 | dq 29 | q 29) at the seven standard slots, one token per slot
  cartesian   up to ``slot_cap`` visible (slot, body) pairs of the all-body grid,
              payload [pos 3 | rot6d 6 | vel 3] x block mask ++ block mask, plus
              a body-id embedding (VR 3-point and planner hand/foot keyframes)
  waypoints   pelvis keyframes (dx, dy, sin dyaw, cos dyaw), slot 0 ahead,
              slots 1..H past keyframes
  object      10-frame sensed object pose history (pose9, never dropped), the
              object keyframe and its H past keyframes; with ``use_shape`` one
              PointNet token of 128 local surface points; with
              ``object_goal_steps`` the object goal trajectory (object mode): one
              pose9 token per future offset, a fourth object type embedding

With ``object_repr = "points"`` the object enters as surface points in the current
torso heading frame instead of poses (the contact student). The observation is the
same (body-frame point set with normals, pose9 history and goals); the network moves
the points itself, x = R p + t with (R, t) a pose9 in the torso heading frame:

  patches     ``object_patches`` tokens: the first points of the FPS set are the
              patch centres, each with its ``patch_neighbors`` nearest points (offsets
              from the centre and normals, a small PointNet) and the centre's own
              position and normal; replaces the PointNet shape token
  keypoints   the first ``object_keypoints`` points of the set, moved by every object
              pose the old tokens carried (sensed history, planner keyframes, goals):
              one token per pose from a shared set encoder over the keypoints'
              positions and their offsets from the current ones
  hints       with ``contact_limbs`` one token per limb (left hand, right hand, left
              foot, right foot): the hinted surface point (index into the set, moved
              like the patches) and its normal, a limb embedding, the onset time bin
              and the hint's age; a limb without a hint is padded out

With ``object_repr = "depth"`` (the deployable student) the object is what the head camera
sees (``perception``), nothing privileged; the planner tokens (root waypoints, object
keyframes) and the sensed pose history are not built:

  patches     ``object_patches`` tokens from the newest camera frame (``cloud_points``
              points in the torso heading frame, a mask): the first points (an FPS of
              their own) are the patch centres, each with its ``patch_neighbors`` nearest
              valid points; a small PointNet on the offsets from the centre (no normals),
              with the centre's position and the frame's age; a patch whose centre is
              not a point is padded out
  history     one token per earlier frame (``cloud_history_frames`` x
              ``cloud_history_points``, newest first, the newest one included): a set
              encoder over the points' positions with the frame's centroid, at the
              frame's age; frames not there are padded out
  goals       one token per goal slot, at its time ahead: the goal cloud
              (``goal.GoalClouds``), where the ``goal_points`` points of a snapshot should
              end up, with where they were in it: a set encoder over both, each about its
              own mean, with the goal's mean and its displacement. A goal without an
              orientation has all its points in one place

Nothing in the tokens refers to the object's body frame, so relabelling it (p -> Q^T p,
R -> R Q) leaves the network's output unchanged. The contact proposer reads the
current proprio token of a hint-free pass: per limb the onset time bin or none
(``contact_bins`` + 1 classes) and a pointer over the surface points (queries against
keys of each point's position, normal and its patch's encoder output).

Every condition token carries a sinusoidal embedding of its time offset
(seconds x ``cond_time_scale``). Two v5 token families that the HOI modes
always pad out (the max-coordinate dense payload and the joint grid) are not
built: padded keys do not enter attention, so the outputs are the same.

Action head: x0-parameterized rectified flow, a FiLM MLP on the noisy action
with zero-initialized modulations and output (it starts at x0 = a_t), and a
deterministic Euler sampler; the HOI recipe starts it from zero noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from tensordict import TensorDict
from torch import nn

# Observation keys of the student (one TensorDict per batch).
PROPRIO = "proprio_history"  # [B, 10, 93]
DENSE = "dense_reduced"  # [B, K, 64]
DENSE_MASK = "dense_mask"  # [B, K]
CART = "cart_grid"  # [B, K, num_bodies, 12]
CART_MASK = "cart_mask"  # [B, K, num_bodies, 3] (pos, rot, vel blocks)
COND_TIMES = "cond_times"  # [B, K] seconds of each slot
WAYPOINTS = "root_waypoints"  # [B, W, 4]
WAYPOINT_TIMES = "root_waypoint_times"  # [B, W]
WAYPOINT_MASK = "root_waypoint_mask"  # [B, W]
OBJECT_HISTORY = "object_history"  # [B, 10, 9]
KEYFRAME_OBJECT = "keyframe_object"  # [B, 9]
KEYFRAME_OBJECT_MASK = "keyframe_object_mask"  # [B, 1]
KEYFRAME_TIME = "keyframe_time"  # [B, 1] seconds to the deadline
PAST_OBJECT = "past_object"  # [B, H, 9]
PAST_OBJECT_MASK = "past_object_mask"  # [B, H]
PAST_OBJECT_TIME = "past_object_time"  # [B, H] seconds since (<= 0)
SHAPE = "object_shape"  # [B, P, 3]
OBJECT_GOAL = "object_goal"  # [B, G, 9] reference object pose ahead (object mode)
OBJECT_GOAL_TIMES = "object_goal_times"  # [B, G] seconds ahead
OBJECT_GOAL_MASK = "object_goal_mask"  # [B, G]
MODE = "mode"  # [B] 0 dense, 1 vr3pt, 2 planner, 3 object (bookkeeping only)
HINT_POINT = "hint_point"  # [B, L] long, index into the object's surface points
HINT_BIN = "hint_bin"  # [B, L] long, onset time bin (CONTACT_BIN_EDGES)
HINT_AGE = "hint_age"  # [B, L] seconds since the hint was decided
HINT_MASK = "hint_mask"  # [B, L]
LABEL_BIN = "contact_label_bin"  # [B, L] long, the onset bin now; contact_bins = none ahead
LABEL_POINT = "contact_label_point"  # [B, L, 3] where that contact is, object body frame
CLOUD = "object_cloud"  # [B, P, 3] newest camera frame, torso heading frame (depth)
CLOUD_MASK = "object_cloud_mask"  # [B, P] 1 = a point
CLOUD_AGE = "object_cloud_age"  # [B, 1] seconds since the frame was taken
CLOUD_HISTORY = "object_cloud_history"  # [B, F, Q, 3] the F newest frames, newest first
CLOUD_HISTORY_MASK = "object_cloud_history_mask"  # [B, F, Q]
CLOUD_HISTORY_AGE = "object_cloud_history_age"  # [B, F]
GOAL_CLOUD = "object_goal_cloud"  # [B, G, Q, 3] where the snapshot's points should be, torso heading frame (depth)
GOAL_SOURCE = "object_goal_source"  # [B, Q, 3] where they were in the snapshot
GOAL_CLOUD_MASK = "object_goal_cloud_mask"  # [B, Q] 1 = a point
INIT_NOISE = "init_noise"  # [B, action_dim] optional sampler start
EXPERT_ACTION = "expert_action"  # [B, action_dim] teacher label (replay only)

BLOCK_WIDTHS = (3, 6, 3)  # pos, rot6d, vel
LIMBS = ("left_hand", "right_hand", "left_foot", "right_foot")
CONTACT_BIN_EDGES = (0.0, 0.25, 0.5, 1.0, 1.5)
"""Onset time bins (seconds ahead): 0 in contact now, then (0, 0.25], (0.25, 0.5],
(0.5, 1], (1, 1.5]; later or never is the extra class "none"."""


@dataclass
class StudentModelCfg:
  """The v5 + C + D/E architecture; defaults are the released numbers."""

  action_dim: int = 29
  num_bodies: int = 33
  num_times: int = 7
  slot_cap: int = 24
  proprio_steps: int = 10
  proprio_dim: int = 93
  proprio_dt: float = 0.02
  dense_dim: int = 64
  num_waypoints: int = 4
  object_history_steps: int = 10
  object_history_dt: float = 0.02
  keyframe_history: int = 2
  """Past keyframes shown in planner mode (ProtoMotions variant v3: 2; 0 = original D/E)."""
  use_shape: bool = True
  """Arm E (v3): one PointNet token of the object's local surface points; False = arm D."""
  object_points: int = 128
  object_goal_steps: int = 0
  """Object goal trajectory tokens (object mode); 0 = none, the three-mode students
  (``DaggerCfg`` turns them on)."""
  object_repr: str = "pose"
  """"pose": pose9 tokens and one PointNet token of the body-frame points (every student
  up to objgoal); "points": the object as surface points in the torso heading frame
  (module doc; the point sets then carry normals)."""
  object_patches: int = 32
  patch_neighbors: int = 8
  object_keypoints: int = 8
  cloud_points: int = 128
  """Depth: points of the newest camera frame (``DepthCfg.cloud_points``)."""
  cloud_history_frames: int = 6
  cloud_history_points: int = 32
  goal_points: int = 32
  """Depth: points of the goal cloud (``DepthCfg.goal_points``)."""
  contact_limbs: int = 0
  """Contact hint tokens and the proposer (points only): 4 = ``LIMBS``; 0 = none."""
  contact_bins: int = len(CONTACT_BIN_EDGES)
  proposer_weight: float = 0.1
  """Weight of the proposer's loss (on the hint-free object-mode samples)."""
  pointer_sigma: float = 0.03
  """Width (m) of the Gaussian soft target of the pointer around the labelled point."""
  pointer_dim: int = 128

  d_model: int = 512
  encoder_num_layers: int = 4
  encoder_num_heads: int = 8
  encoder_ffn_dim: int = 1024
  head_hidden_dims: tuple[int, ...] = (512, 512)
  time_embed_dim: int = 64
  cond_time_scale: float = 0.25
  num_denoise_steps: int = 6
  init_noise_scale: float = 1.0
  obs_clamp: float = 5.0

  @property
  def points(self) -> bool:
    return self.object_repr == "points"

  @property
  def depth(self) -> bool:
    return self.object_repr == "depth"

  @property
  def point_dim(self) -> int:
    """Columns per surface point: position, plus the normal in points mode."""
    return 6 if self.points else 3

  train_condition_dropout: float = 0.05
  time_logit_mean: float = -0.4
  time_logit_std: float = 1.0
  condition_mask_keys: tuple[str, ...] = field(
    default=(DENSE_MASK, CART_MASK, WAYPOINT_MASK, KEYFRAME_OBJECT_MASK, PAST_OBJECT_MASK, OBJECT_GOAL_MASK)
  )


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
  """NeRF-style embedding of ``t`` (B, 1) -> (B, dim), as ProtoMotions'."""
  half = dim // 2
  freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half, 1))
  args = t * freqs.unsqueeze(0) * 1000.0
  emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
  if emb.shape[-1] < dim:
    emb = nn.functional.pad(emb, (0, dim - emb.shape[-1]))
  return emb


class RunningMeanStd(nn.Module):
  """Per-element running mean / variance (Welford, float64), clamped output."""

  def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-5, clamp: float | None = 5.0):
    super().__init__()
    self.epsilon, self.clamp = epsilon, clamp
    self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
    self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
    self.register_buffer("count", torch.ones((), dtype=torch.long))

  def normalize(self, x: torch.Tensor) -> torch.Tensor:
    out = (x - self.mean.float()) / torch.sqrt(self.var.float() + self.epsilon)
    return out if self.clamp is None else out.clamp(-self.clamp, self.clamp)

  @torch.no_grad()
  def record(self, x: torch.Tensor) -> None:
    """Add the rows of ``x`` (N, *shape); physics blow-ups are bounded first."""
    x = x.reshape(-1, *self.mean.shape).double().nan_to_num(0.0, 100.0, -100.0).clamp(-100.0, 100.0)
    n = x.shape[0]
    if n == 0:
      return
    mean, var = x.mean(0), x.var(0, unbiased=False)
    total = self.count + n
    delta = mean - self.mean
    m2 = self.var * self.count + var * n + delta.square() * self.count * n / total
    self.mean += delta * n / total
    self.var.copy_(m2 / total)
    self.count.fill_(int(total))


class FiLMDenoiseHead(nn.Module):
  """Small MLP on the noisy action, FiLM-modulated by the condition; zero-initialized
  modulations and output, so it starts at x0_hat = a_t."""

  def __init__(self, action_dim: int, hidden_dims: tuple[int, ...], cond_dim: int):
    super().__init__()
    self.blocks, self.mods = nn.ModuleList(), nn.ModuleList()
    prev = action_dim
    for h in hidden_dims:
      self.blocks.append(nn.Linear(prev, h))
      mod = nn.Linear(cond_dim, 2 * h)
      nn.init.zeros_(mod.weight)
      nn.init.zeros_(mod.bias)
      self.mods.append(mod)
      prev = h
    self.out = nn.Linear(prev, action_dim)
    nn.init.zeros_(self.out.weight)
    nn.init.zeros_(self.out.bias)

  def forward(self, a_t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    h = a_t
    for block, mod in zip(self.blocks, self.mods, strict=True):
      scale, shift = mod(cond).chunk(2, dim=-1)
      h = nn.functional.silu(block(h) * (1.0 + scale) + shift)
    return a_t + self.out(h)


def _mlp(width_in: int, d: int) -> nn.Sequential:
  return nn.Sequential(nn.Linear(width_in, 128), nn.SiLU(), nn.Linear(128, d))


def rot6_matrix(r6: torch.Tensor) -> torch.Tensor:
  """``rot6`` (rotated x and z axes) -> rotation matrix (..., 3, 3), Gram-Schmidt from x."""
  x = nn.functional.normalize(r6[..., :3], dim=-1, eps=1e-6)
  z = r6[..., 3:6]
  z = nn.functional.normalize(z - (z * x).sum(-1, keepdim=True) * x, dim=-1, eps=1e-6)
  return torch.stack([x, torch.cross(z, x, dim=-1), z], dim=-1)


IDENTITY_POSE9 = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _hide_poses(pose: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
  """Masked pose9s (B, T, 9) replaced by the identity: hidden poses may be zeros, whose
  rotation would be undefined (and its gradient NaN) in points mode."""
  identity = pose.new_tensor(IDENTITY_POSE9)
  return torch.where(visible.unsqueeze(-1), pose, identity)


def full_precision(x: torch.Tensor):
  """Autocast off: point geometry stays float32 (bfloat16 would round a point 2 m away
  to ~1.6 cm, as coarse as the offsets between neighbouring points)."""
  return torch.autocast(device_type=x.device.type, enabled=False)


def move_points(pose: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
  """Body-frame ``points`` (B, P, 3) placed by pose9s ``pose`` (B, T, 9) -> (B, T, P, 3)."""
  with full_precision(pose):
    rot = rot6_matrix(pose[..., 3:9].float())
    return torch.einsum("btij,bpj->btpi", rot, points.float()) + pose[:, :, None, :3].float()


def turn_vectors(pose: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
  """Like ``move_points`` without the translation (normals)."""
  with full_precision(pose):
    return torch.einsum("btij,bpj->btpi", rot6_matrix(pose[..., 3:9].float()), vectors.float())


# Parameter groups (ProtoMotions names), for per-group learning rates.
GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
  "proprio": ("proprio_tokenizer.", "proprio_embed"),
  "human": ("dense_tokenizer.", "dense_embed"),
  "cartesian": ("slot_tokenizer.", "body_embed.", "slot_embed"),
  "goals": ("root_waypoint_encoder.", "root_waypoint_embedding"),
  "object": (
    "object_pose_encoder.", "object_type_embeddings", "object_point_mlp.", "object_shape_projection.",
    "patch_point_mlp.", "patch_projection.", "keypoint_mlp.", "keypoint_projection.",
    "cloud_history_", "goal_point_mlp.", "goal_projection.",
  ),
  "contact": ("hint_", "limb_", "proposer_"),
  "condition_time": ("cond_time_mlp.",),
  "transformer": ("cond_encoder.",),
  "action_head": ("head.", "time_mlp."),
}


class FlowStudent(nn.Module):
  """See the module doc. ``forward`` samples an action; ``loss`` is the flow-matching loss."""

  def __init__(self, cfg: StudentModelCfg):
    super().__init__()
    self.cfg = cfg
    d = cfg.d_model
    k, nb = cfg.num_times, cfg.num_bodies

    self.proprio_norm = RunningMeanStd((cfg.proprio_dim,), clamp=cfg.obs_clamp)
    self.dense_norm = RunningMeanStd((k * cfg.dense_dim,), clamp=cfg.obs_clamp)
    self.cart_norm = RunningMeanStd((k * nb * 12,), clamp=cfg.obs_clamp)

    self.proprio_tokenizer = nn.Sequential(nn.Linear(cfg.proprio_dim, d), nn.SiLU(), nn.Linear(d, d))
    self.proprio_embed = nn.Parameter(torch.zeros(1, 1, d))
    self.dense_tokenizer = nn.Linear(cfg.dense_dim, d)
    self.dense_embed = nn.Parameter(torch.zeros(1, 1, d))  # v4+: one embedding for every slot
    self.slot_tokenizer = nn.Linear(12 + 3, d)
    self.body_embed = nn.Embedding(nb, d)
    nn.init.zeros_(self.body_embed.weight)
    self.slot_embed = nn.Parameter(torch.zeros(1, 1, d))
    self.root_waypoint_encoder = _mlp(4, d)
    self.root_waypoint_embedding = nn.Parameter(torch.zeros(1, d))
    if cfg.object_repr not in ("pose", "points", "depth"):
      raise ValueError("object_repr must be 'pose', 'points' or 'depth'")
    if cfg.depth and (cfg.use_shape or cfg.contact_limbs or cfg.keyframe_history or not cfg.object_goal_steps):
      raise ValueError("depth students have goals and no mesh points, hints or planner keyframes")
    if cfg.depth and not cfg.object_patches <= cfg.cloud_points >= max(cfg.cloud_history_points, cfg.patch_neighbors):
      raise ValueError("patches, neighbours and history points must fit the camera frame")
    if cfg.points and not cfg.use_shape:
      raise ValueError("object_repr 'points' needs the surface points (use_shape)")
    if cfg.contact_limbs and not (cfg.points and cfg.object_goal_steps):
      raise ValueError("contact hints need object_repr 'points' and the object goal tokens")
    if cfg.points and not cfg.object_keypoints <= cfg.object_points >= max(cfg.object_patches, cfg.patch_neighbors):
      raise ValueError("keypoints, patches and neighbours must fit the point set")
    # history, keyframe, shape (, goal trajectory)
    self.object_type_embeddings = nn.Parameter(torch.zeros(4 if cfg.object_goal_steps else 3, d))
    if cfg.depth:
      self.patch_point_mlp = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU())
      self.patch_projection = _mlp(128 + 3, d)
      self.cloud_history_mlp = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU())
      self.cloud_history_projection = _mlp(128 + 3, d)
      self.goal_point_mlp = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU())
      self.goal_projection = _mlp(128 + 6, d)
    elif not cfg.points:
      self.object_pose_encoder = _mlp(9, d)
      if cfg.use_shape:
        self.object_point_mlp = nn.Sequential(
          nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
        )
        self.object_shape_projection = nn.Linear(128, d)
    else:
      self.patch_point_mlp = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU())
      self.patch_projection = _mlp(128 + 6, d)
      self.keypoint_mlp = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU())
      self.keypoint_projection = nn.Linear(128, d)
    if cfg.contact_limbs:
      nl = cfg.contact_limbs
      self.hint_point_mlp = _mlp(6, d)
      self.hint_bin_embed = nn.Embedding(cfg.contact_bins + 1, d)
      self.hint_embed = nn.Parameter(torch.zeros(1, 1, d))
      self.limb_embed = nn.Parameter(torch.zeros(nl, d))
      self.limb_query = nn.Parameter(torch.randn(nl, d) * 0.02)
      self.proposer_time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, cfg.contact_bins + 1))
      self.proposer_query = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, cfg.pointer_dim))
      self.proposer_key = nn.Sequential(nn.Linear(6 + d, d), nn.SiLU(), nn.Linear(d, cfg.pointer_dim))
    self.cond_time_mlp = nn.Sequential(nn.Linear(cfg.time_embed_dim, d), nn.SiLU(), nn.Linear(d, d))

    layer = nn.TransformerEncoderLayer(
      d_model=d, nhead=cfg.encoder_num_heads, dim_feedforward=cfg.encoder_ffn_dim, dropout=0.0,
      activation="gelu", batch_first=True, norm_first=True,
    )  # fmt: skip
    self.cond_encoder = nn.TransformerEncoder(layer, num_layers=cfg.encoder_num_layers, enable_nested_tensor=False)
    self.time_mlp = nn.Sequential(nn.Linear(cfg.time_embed_dim, d), nn.SiLU(), nn.Linear(d, d))
    self.head = FiLMDenoiseHead(cfg.action_dim, cfg.head_hidden_dims, cond_dim=d)

    self.register_buffer("_proprio_offsets", (torch.arange(1 - cfg.proprio_steps, 1) * cfg.proprio_dt).float())
    self.register_buffer(
      "_object_offsets", (torch.arange(1 - cfg.object_history_steps, 1) * cfg.object_history_dt).float()
    )
    self.register_buffer("_block_widths", torch.tensor(BLOCK_WIDTHS))

  # ------------------------------------------------------------------ inputs

  @property
  def in_keys(self) -> list[str]:
    if self.cfg.depth:
      return [PROPRIO, DENSE, DENSE_MASK, CART, CART_MASK, COND_TIMES, CLOUD, CLOUD_MASK, CLOUD_AGE, CLOUD_HISTORY,
              CLOUD_HISTORY_MASK, CLOUD_HISTORY_AGE, GOAL_CLOUD, GOAL_SOURCE, GOAL_CLOUD_MASK, OBJECT_GOAL_TIMES,
              OBJECT_GOAL_MASK]  # fmt: skip
    keys = [PROPRIO, DENSE, DENSE_MASK, CART, CART_MASK, COND_TIMES, WAYPOINTS, WAYPOINT_TIMES, WAYPOINT_MASK,
            OBJECT_HISTORY, KEYFRAME_OBJECT, KEYFRAME_OBJECT_MASK, KEYFRAME_TIME]  # fmt: skip
    if self.cfg.keyframe_history:
      keys += [PAST_OBJECT, PAST_OBJECT_MASK, PAST_OBJECT_TIME]
    if self.cfg.use_shape:
      keys.append(SHAPE)
    if self.cfg.object_goal_steps:
      keys += [OBJECT_GOAL, OBJECT_GOAL_TIMES, OBJECT_GOAL_MASK]
    if self.cfg.contact_limbs:
      keys += [HINT_POINT, HINT_BIN, HINT_AGE, HINT_MASK]
    return keys

  @torch.no_grad()
  def record_normalization(self, td: TensorDict) -> None:
    """Update the input statistics from collected observations (unmasked payloads;
    the proprio frames that pad the episode start are left out)."""
    frames = td[PROPRIO].float().reshape(-1, self.cfg.proprio_dim)
    self.proprio_norm.record(frames[frames.abs().amax(-1) > 0])
    self.dense_norm.record(td[DENSE].float().flatten(1))
    self.cart_norm.record(td[CART].float().flatten(1))

  def parameter_group(self, name: str) -> str:
    for group, starts in GROUP_PREFIXES.items():
      if name.startswith(starts):
        return group
    raise KeyError(f"parameter {name} is in no group")

  # ----------------------------------------------------------------- encoder

  def _time_tokens(self, times: torch.Tensor) -> torch.Tensor:
    """[B, K] offsets (seconds) -> [B, K, d]."""
    b, k = times.shape
    emb = sinusoidal_time_embedding(times.reshape(-1, 1) * self.cfg.cond_time_scale, self.cfg.time_embed_dim)
    return self.cond_time_mlp(emb).view(b, k, -1)

  def encode_cond(self, td: TensorDict) -> torch.Tensor:
    """Condition feature (B, d): the encoder output at the current proprio token."""
    return self._encode(td)[0]

  def _encode(self, td: TensorDict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``encode_cond`` and, in points mode, what the proposer reads: the surface points
    and normals in the torso heading frame, each point's patch and the patches' outputs."""
    cfg = self.cfg
    history = td[PROPRIO].float()
    b = history.shape[0]
    device = history.device
    k, nb = cfg.num_times, cfg.num_bodies

    # Proprio history: tokens at offsets -0.18..0 s; startup zero frames are padded out.
    pad = history.abs().amax(dim=-1) == 0
    pad[:, -1] = False
    frames = self.proprio_norm.normalize(history).masked_fill(pad.unsqueeze(-1), 0.0)
    tokens = [self.proprio_tokenizer(frames) + self.proprio_embed + self._time_tokens(self._proprio_offsets.expand(b, -1))]
    pads = [pad]
    current = cfg.proprio_steps - 1

    times = td[COND_TIMES].float().view(b, k)
    t_emb = self._time_tokens(times)

    # Dense reduced reference: one token per slot.
    dense_mask = td[DENSE_MASK].float().view(b, k)
    dense = self.dense_norm.normalize(td[DENSE].float().flatten(1)).view(b, k, cfg.dense_dim)
    dense = dense.masked_fill(dense_mask.unsqueeze(-1) < 0.5, 0.0)
    tokens.append(self.dense_tokenizer(dense) + self.dense_embed + t_emb)
    pads.append(dense_mask < 0.5)

    # Cartesian entity slots: the slot_cap visible (slot, body) pairs.
    cart_mask = td[CART_MASK].float().view(b, k, nb, 3)
    grid = self.cart_norm.normalize(td[CART].float().flatten(1)).view(b, k, nb, 12)
    block = torch.repeat_interleave(cart_mask, self._block_widths, dim=-1)
    payload = torch.cat([grid * block, cart_mask], dim=-1)  # [B, K, Bd, 15]
    pair_visible = cart_mask.amax(dim=-1).view(b, k * nb)
    cap = min(cfg.slot_cap, k * nb)
    sel = pair_visible.topk(cap, dim=-1, sorted=True).indices
    sel_visible = torch.gather(pair_visible, 1, sel) > 0.5
    slot_payload = torch.gather(payload.view(b, k * nb, 15), 1, sel.unsqueeze(-1).expand(-1, -1, 15))
    slot_t = torch.gather(t_emb, 1, (sel // nb).unsqueeze(-1).expand(-1, -1, t_emb.shape[-1]))
    tokens.append(self.slot_tokenizer(slot_payload) + self.body_embed(sel % nb) + slot_t + self.slot_embed)
    pads.append(~sel_visible)
    if cfg.depth:
      return self._encode_depth(td, tokens, pads, current)

    # Root waypoints (planner): slot 0 ahead, slots 1..H past keyframes.
    w = cfg.num_waypoints
    visible = td[WAYPOINT_MASK].float().view(b, w) > 0.5
    value = td[WAYPOINTS].float().view(b, w, 4).masked_fill(~visible.unsqueeze(-1), 0.0)
    wp_times = td[WAYPOINT_TIMES].float().view(b, w).masked_fill(~visible, 0.0)
    token = self.root_waypoint_encoder(value) + self.root_waypoint_embedding + self._time_tokens(wp_times)
    tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
    pads.append(~visible)

    # Object: sensed history (never dropped), keyframe and past keyframes, shape, goals.
    aux: dict[str, torch.Tensor] = {}
    if cfg.points:
      surface = td[SHAPE].float().view(b, cfg.object_points, 6)
      pts, normals = surface[..., :3], surface[..., 3:]
      history = td[OBJECT_HISTORY].float().view(b, cfg.object_history_steps, 9)
      now = history[:, -1:]
      keypoints = pts[:, : cfg.object_keypoints]
      key_now = move_points(now, keypoints)[:, 0]
      encode = lambda pose: self._keypoint_tokens(pose, keypoints, key_now)  # noqa: E731
    else:
      encode = self.object_pose_encoder
    obj = td[OBJECT_HISTORY].float().view(b, cfg.object_history_steps, 9)
    tokens.append(
      encode(obj) + self.object_type_embeddings[0]
      + self._time_tokens(self._object_offsets.expand(b, -1))
    )  # fmt: skip
    pads.append(torch.zeros(b, cfg.object_history_steps, dtype=torch.bool, device=device))
    visible = td[KEYFRAME_OBJECT_MASK].float().view(b, 1) > 0.5
    value = _hide_poses(td[KEYFRAME_OBJECT].float().view(b, 1, 9), visible)
    remaining = td[KEYFRAME_TIME].float().view(b, 1).masked_fill(~visible, 0.0)
    token = encode(value) + self.object_type_embeddings[1] + self._time_tokens(remaining)
    tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
    pads.append(~visible)
    if cfg.keyframe_history:
      h = cfg.keyframe_history
      visible = td[PAST_OBJECT_MASK].float().view(b, h) > 0.5
      value = _hide_poses(td[PAST_OBJECT].float().view(b, h, 9), visible)
      elapsed = td[PAST_OBJECT_TIME].float().view(b, h).masked_fill(~visible, 0.0)
      token = encode(value) + self.object_type_embeddings[1] + self._time_tokens(elapsed)
      tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
      pads.append(~visible)
    patch_at = None
    if cfg.points:
      ego = move_points(now, pts)[:, 0]
      ego_normals = turn_vectors(now, normals)[:, 0]
      patch, assign = self._patch_tokens(pts, ego, ego_normals)
      patch_at = sum(t.shape[1] for t in tokens)
      tokens.append(patch + self.object_type_embeddings[2])
      pads.append(torch.zeros(b, cfg.object_patches, dtype=torch.bool, device=device))
      aux.update(points=ego, normals=ego_normals, assign=assign)
    elif cfg.use_shape:
      points = td[SHAPE].float()[..., :3].reshape(b, cfg.object_points, 3)  # a bank with normals works too
      shape = self.object_shape_projection(self.object_point_mlp(points).amax(dim=1))
      tokens.append((shape + self.object_type_embeddings[2])[:, None])
      pads.append(torch.zeros(b, 1, dtype=torch.bool, device=device))
    if cfg.object_goal_steps:
      g = cfg.object_goal_steps
      visible = td[OBJECT_GOAL_MASK].float().view(b, g) > 0.5
      value = _hide_poses(td[OBJECT_GOAL].float().view(b, g, 9), visible)
      ahead = td[OBJECT_GOAL_TIMES].float().view(b, g).masked_fill(~visible, 0.0)
      token = encode(value) + self.object_type_embeddings[3] + self._time_tokens(ahead)
      tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
      pads.append(~visible)
    if cfg.contact_limbs:
      nl = cfg.contact_limbs
      visible = td[HINT_MASK].float().view(b, nl) > 0.5
      idx = td[HINT_POINT].long().view(b, nl).clamp(0, cfg.object_points - 1)
      at = idx.unsqueeze(-1).expand(-1, -1, 3)
      where = torch.cat([torch.gather(ego, 1, at), torch.gather(ego_normals, 1, at)], dim=-1)
      age = td[HINT_AGE].float().view(b, nl).masked_fill(~visible, 0.0)
      bins = td[HINT_BIN].long().view(b, nl).clamp(0, cfg.contact_bins)
      token = (
        self.hint_point_mlp(where) + self.hint_bin_embed(bins) + self.limb_embed + self.hint_embed
        + self._time_tokens(-age)
      )  # fmt: skip
      tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
      pads.append(~visible)

    out = self.cond_encoder(torch.cat(tokens, dim=1), src_key_padding_mask=torch.cat(pads, dim=1))
    if patch_at is not None:
      aux["patches"] = out[:, patch_at : patch_at + cfg.object_patches]
    return out[:, current], aux

  def _encode_depth(
    self, td: TensorDict, tokens: list[torch.Tensor], pads: list[torch.Tensor], current: int
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The depth student's object tokens (module doc) after the robot's; the aux dict is empty."""
    cfg = self.cfg
    b = tokens[0].shape[0]
    c, f, q = cfg.object_patches, cfg.cloud_history_frames, cfg.cloud_history_points
    cloud = td[CLOUD].float().view(b, cfg.cloud_points, 3)
    mask = td[CLOUD_MASK].float().view(b, cfg.cloud_points) > 0.5
    patch = self._cloud_patches(cloud, mask)
    centre_ok = mask[:, :c]
    age = td[CLOUD_AGE].float().view(b, 1).expand(b, c)
    tokens.append((patch + self.object_type_embeddings[2] + self._time_tokens(-age)).masked_fill(~centre_ok[..., None], 0.0))
    pads.append(~centre_ok)

    frames = td[CLOUD_HISTORY].float().view(b, f, q, 3)
    fmask = td[CLOUD_HISTORY_MASK].float().view(b, f, q) > 0.5
    there = fmask.any(-1)
    with full_precision(frames):
      w = fmask.float().unsqueeze(-1)
      centroid = (frames * w).sum(2) / w.sum(2).clamp_min(1.0)
    feat = self.cloud_history_mlp(frames).masked_fill(~fmask[..., None], -1e4).amax(2)
    feat = feat.masked_fill(~there[..., None], 0.0)
    ages = td[CLOUD_HISTORY_AGE].float().view(b, f).masked_fill(~there, 0.0)
    token = self.cloud_history_projection(torch.cat([feat, centroid], -1)) + self.object_type_embeddings[0]
    tokens.append((token + self._time_tokens(-ages)).masked_fill(~there[..., None], 0.0))
    pads.append(~there)

    g = cfg.object_goal_steps
    visible = td[OBJECT_GOAL_MASK].float().view(b, g) > 0.5
    ahead = td[OBJECT_GOAL_TIMES].float().view(b, g).masked_fill(~visible, 0.0)
    token = self._goal_tokens(td, visible) + self.object_type_embeddings[3] + self._time_tokens(ahead)
    tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
    pads.append(~visible)

    out = self.cond_encoder(torch.cat(tokens, dim=1), src_key_padding_mask=torch.cat(pads, dim=1))
    return out[:, current], {}

  def _goal_tokens(self, td: TensorDict, visible: torch.Tensor) -> torch.Tensor:
    """One token (B, G, d) per goal cloud, before the type and time embeddings."""
    b, g, q = *visible.shape, self.cfg.goal_points
    goal = td[GOAL_CLOUD].float().view(b, g, q, 3)
    source = td[GOAL_SOURCE].float().view(b, 1, q, 3)
    ok = (td[GOAL_CLOUD_MASK].float().view(b, 1, q) > 0.5) & visible.unsqueeze(-1)  # (B, G, Q)
    with full_precision(goal):
      w = ok.float().unsqueeze(-1)
      n = w.sum(2, keepdim=True).clamp_min(1.0)
      goal, source = goal * w, source * w
      goal_mean, source_mean = goal.sum(2, keepdim=True) / n, source.sum(2, keepdim=True) / n
      feat = torch.cat([goal - goal_mean, source - source_mean], -1) * w
      where = torch.cat([goal_mean, goal_mean - source_mean], -1)[:, :, 0]
    pooled = self.goal_point_mlp(feat).masked_fill(~ok[..., None], -1e4).amax(2)
    pooled = pooled.masked_fill(~ok.any(-1, keepdim=True), 0.0)
    return self.goal_projection(torch.cat([pooled, where], -1))

  def _cloud_patches(self, cloud: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Patch tokens (B, C, d) of a camera frame (B, P, 3) with its mask (B, P): around the
    first C points, each with its ``patch_neighbors`` nearest valid points (the centre
    itself among them; a missing neighbour is left out of the max)."""
    cfg = self.cfg
    c, k = cfg.object_patches, cfg.patch_neighbors
    b = cloud.shape[0]
    with full_precision(cloud):
      cloud = cloud.float()
      dist = torch.cdist(cloud[:, :c], cloud).masked_fill(~mask[:, None], torch.inf)  # (B, C, P)
      near_d, near = dist.topk(k, dim=-1, largest=False)
      ok = torch.isfinite(near_d)
      centre = cloud[:, :c]
      offset = torch.gather(cloud, 1, near.reshape(b, c * k, 1).expand(-1, -1, 3)).view(b, c, k, 3) - centre[:, :, None]
      offset = offset.masked_fill(~ok[..., None], 0.0)
    pooled = self.patch_point_mlp(offset).masked_fill(~ok[..., None], -1e4).amax(dim=2)
    pooled = pooled.masked_fill(~ok.any(-1, keepdim=True), 0.0)
    return self.patch_projection(torch.cat([pooled, centre], dim=-1))

  def _keypoint_tokens(self, pose: torch.Tensor, keypoints: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
    """One token per pose9 (B, T, 9): the keypoints moved there, with their offsets from
    where they are now (B, K, 3), a shared PointNet, max over the keypoints."""
    x = move_points(pose, keypoints)
    with full_precision(x):
      feat = torch.cat([x, x - now[:, None]], dim=-1)
    return self.keypoint_projection(self.keypoint_mlp(feat).amax(dim=2))

  def _patch_tokens(
    self, body: torch.Tensor, ego: torch.Tensor, normals: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch tokens (B, C, d) around the first C points, and each point's patch (B, P).
    Neighbours are found in the body frame (the object is rigid: the same as in the
    torso frame, without the sensor noise of its pose)."""
    cfg = self.cfg
    c, k = cfg.object_patches, cfg.patch_neighbors
    b = body.shape[0]
    with full_precision(ego):
      body = body.float()
      dist = torch.cdist(body[:, :c], body)  # (B, C, P)
      near = dist.topk(k, dim=-1, largest=False).indices  # (B, C, k)
      assign = dist.argmin(dim=1)  # (B, P)
      flat = near.reshape(b, c * k, 1).expand(-1, -1, 3)
      centre, centre_n = ego[:, :c], normals[:, :c]
      offset = torch.gather(ego, 1, flat).view(b, c, k, 3) - centre[:, :, None]
      feat = torch.cat([offset, torch.gather(normals, 1, flat).view(b, c, k, 3)], dim=-1)
    pooled = self.patch_point_mlp(feat).amax(dim=2)
    return self.patch_projection(torch.cat([pooled, centre, centre_n], dim=-1)), assign

  # ---------------------------------------------------------------- proposer

  def proposer_logits(self, h: torch.Tensor, aux: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Per limb: onset bin logits (B, L, contact_bins + 1; the last class is none) and
    pointer logits over the surface points (B, L, P)."""
    q = h[:, None] + self.limb_query
    time_logits = self.proposer_time(q)
    patch = torch.gather(aux["patches"], 1, aux["assign"].unsqueeze(-1).expand(-1, -1, h.shape[-1]))
    keys = self.proposer_key(torch.cat([aux["points"], aux["normals"], patch], dim=-1))
    point_logits = torch.einsum("bld,bpd->blp", self.proposer_query(q), keys) / math.sqrt(self.cfg.pointer_dim)
    return time_logits, point_logits

  @torch.no_grad()
  def propose(
    self, td: TensorDict, sample: bool = False, generator: torch.Generator | None = None
  ) -> dict[str, torch.Tensor]:
    """Contact hints from a hint-free pass: per limb the onset bin and the point (argmax,
    or drawn with ``sample``), whether a hint is given (bin not none) and the log
    probability of the choice (``hint_log_prob``, summed over limbs)."""
    td = td.clone(False)
    td[HINT_MASK] = torch.zeros_like(td[HINT_MASK])
    h, aux = self._encode(td)
    time_logits, point_logits = self.proposer_logits(h, aux)
    lt, lp = time_logits.float().log_softmax(-1), point_logits.float().log_softmax(-1)
    if sample:
      bins = torch.multinomial(lt.exp().flatten(0, 1), 1, generator=generator).view(lt.shape[:2])
      point = torch.multinomial(lp.exp().flatten(0, 1), 1, generator=generator).view(lp.shape[:2])
    else:
      bins, point = lt.argmax(-1), lp.argmax(-1)
    given = bins < self.cfg.contact_bins
    logp = lt.gather(-1, bins[..., None])[..., 0] + torch.where(given, lp.gather(-1, point[..., None])[..., 0], 0.0)
    return {HINT_BIN: bins, HINT_POINT: point, HINT_MASK: given.float(), "hint_log_prob": logp.sum(-1)}

  def proposer_loss(
    self, h: torch.Tensor, aux: dict[str, torch.Tensor], td: TensorDict, free: torch.Tensor
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cross-entropy of the onset bins and a soft cross-entropy of the pointer (Gaussian
    of ``pointer_sigma`` around the labelled point, over the sample's own point set),
    on the samples ``free`` (B,) only."""
    cfg = self.cfg
    time_logits, point_logits = self.proposer_logits(h, aux)
    label = td[LABEL_BIN].long()
    w = free.float()[:, None].expand_as(label)
    ce = nn.functional.cross_entropy(time_logits.float().flatten(0, 1), label.flatten(), reduction="none").view_as(w)
    n = w.sum().clamp(min=1.0)
    time_ce = (ce * w).sum() / n
    acc = ((time_logits.argmax(-1) == label).float() * w).sum() / n
    body = td[SHAPE].float()[..., :3]
    d2 = (body[:, None] - td[LABEL_POINT].float()[:, :, None]).square().sum(-1)  # (B, L, P)
    target = (-d2 / (2 * cfg.pointer_sigma**2)).softmax(-1)
    lp = point_logits.float().log_softmax(-1)
    wp = w * (label < cfg.contact_bins).float()
    m = wp.sum().clamp(min=1.0)
    point_ce = (-(target * lp).sum(-1) * wp).sum() / m
    hit = (d2.gather(-1, lp.argmax(-1, keepdim=True))[..., 0] <= (2 * cfg.pointer_sigma) ** 2).float()
    info = {
      "proposer_time_ce": time_ce.detach(), "proposer_time_acc": acc.detach(),
      "proposer_point_ce": point_ce.detach(), "proposer_point_hit": ((hit * wp).sum() / m).detach(),
      "proposer_samples": free.float().sum().detach(),
    }  # fmt: skip
    return time_ce + point_ce, info


  # -------------------------------------------------------------------- head

  def _head_x0(self, feat: torch.Tensor, a_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    cond = feat + self.time_mlp(sinusoidal_time_embedding(t, self.cfg.time_embed_dim))
    return self.head(a_t, cond)

  def x0_pred(self, td: TensorDict, a_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return self._head_x0(self.encode_cond(td), a_t, t)

  @torch.no_grad()
  def forward(self, td: TensorDict) -> torch.Tensor:
    """Sample an action: the Euler sampler from ``td[INIT_NOISE]`` (else N(0, I))
    times ``init_noise_scale``; the HOI recipe passes zeros."""
    feat = self.encode_cond(td)
    b = feat.shape[0]
    if INIT_NOISE in td.keys():
      a = td[INIT_NOISE].float().clone()
    else:
      a = torch.randn(b, self.cfg.action_dim, device=feat.device)
    a = a * self.cfg.init_noise_scale
    n = max(int(self.cfg.num_denoise_steps), 1)
    dt = 1.0 / n
    for step in range(n):
      t = torch.full((b, 1), step * dt, device=feat.device)
      x0 = self._head_x0(feat, a, t)
      a = a + (x0 - a) / max(1.0 - step * dt, dt) * dt
    return a

  def act(self, td: TensorDict, noise_scale: float = 0.0) -> torch.Tensor:
    """The sampler from ``noise_scale`` x N(0, I): zero noise (deterministic) by default;
    1 is the noise the flow-matching loss trains from."""
    td = td.clone(False)
    shape = (td.batch_size[0], self.cfg.action_dim)
    dev = td[PROPRIO].device
    td[INIT_NOISE] = torch.zeros(shape, device=dev)
    if noise_scale > 0:  # forward() multiplies by init_noise_scale
      td[INIT_NOISE] = torch.randn(shape, device=dev) * (noise_scale / self.cfg.init_noise_scale)
    return self(td)

  def loss(
    self, td: TensorDict, target: torch.Tensor, generator: torch.Generator | None = None
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Flow-matching x0 loss on teacher actions; condition dropout on the mask keys. With
    contact hints, plus ``proposer_weight`` x the proposer's loss on the object-mode
    samples that show no hint (decided before the dropout)."""
    cfg = self.cfg
    td = td.clone(False)
    free = None
    if cfg.contact_limbs:
      free = (td[OBJECT_GOAL_MASK].amax(-1) > 0.5) & (td[HINT_MASK].amax(-1) < 0.5)
    drop = cfg.train_condition_dropout
    if drop > 0:
      for key in cfg.condition_mask_keys:
        if key in td.keys():
          mask = td[key]
          keep = torch.rand(mask.shape, device=mask.device, generator=generator) >= drop
          td[key] = mask * keep
    b = target.shape[0]
    noise = torch.randn(target.shape, device=target.device, generator=generator)
    t = torch.sigmoid(cfg.time_logit_mean + cfg.time_logit_std * torch.randn(b, 1, device=target.device, generator=generator))
    a_t = (1.0 - t) * noise + t * target
    h, aux = self._encode(td)
    x0 = self._head_x0(h, a_t, t)
    fm = (x0 - target).square().mean()
    info = {"loss": fm.detach(), "x0_err": (x0 - target).norm(dim=-1).mean().detach()}
    if free is None:
      return fm, info
    prop, prop_info = self.proposer_loss(h, aux, td, free)
    return fm + cfg.proposer_weight * prop, {**info, **prop_info}
