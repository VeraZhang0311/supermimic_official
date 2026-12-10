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
              PointNet token of 128 local surface points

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
MODE = "mode"  # [B] 0 dense, 1 vr3pt, 2 planner (bookkeeping only)
INIT_NOISE = "init_noise"  # [B, action_dim] optional sampler start
EXPERT_ACTION = "expert_action"  # [B, action_dim] teacher label (replay only)

BLOCK_WIDTHS = (3, 6, 3)  # pos, rot6d, vel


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

  train_condition_dropout: float = 0.05
  time_logit_mean: float = -0.4
  time_logit_std: float = 1.0
  condition_mask_keys: tuple[str, ...] = field(
    default=(DENSE_MASK, CART_MASK, WAYPOINT_MASK, KEYFRAME_OBJECT_MASK, PAST_OBJECT_MASK)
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


# Parameter groups (ProtoMotions names), for per-group learning rates.
GROUP_PREFIXES: dict[str, tuple[str, ...]] = {
  "proprio": ("proprio_tokenizer.", "proprio_embed"),
  "human": ("dense_tokenizer.", "dense_embed"),
  "cartesian": ("slot_tokenizer.", "body_embed.", "slot_embed"),
  "goals": ("root_waypoint_encoder.", "root_waypoint_embedding"),
  "object": ("object_pose_encoder.", "object_type_embeddings", "object_point_mlp.", "object_shape_projection."),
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
    self.object_pose_encoder = _mlp(9, d)
    self.object_type_embeddings = nn.Parameter(torch.zeros(3, d))  # history, keyframe, shape
    if cfg.use_shape:
      self.object_point_mlp = nn.Sequential(
        nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
      )
      self.object_shape_projection = nn.Linear(128, d)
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
    keys = [PROPRIO, DENSE, DENSE_MASK, CART, CART_MASK, COND_TIMES, WAYPOINTS, WAYPOINT_TIMES, WAYPOINT_MASK,
            OBJECT_HISTORY, KEYFRAME_OBJECT, KEYFRAME_OBJECT_MASK, KEYFRAME_TIME]  # fmt: skip
    if self.cfg.keyframe_history:
      keys += [PAST_OBJECT, PAST_OBJECT_MASK, PAST_OBJECT_TIME]
    if self.cfg.use_shape:
      keys.append(SHAPE)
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

    # Root waypoints (planner): slot 0 ahead, slots 1..H past keyframes.
    w = cfg.num_waypoints
    visible = td[WAYPOINT_MASK].float().view(b, w) > 0.5
    value = td[WAYPOINTS].float().view(b, w, 4).masked_fill(~visible.unsqueeze(-1), 0.0)
    wp_times = td[WAYPOINT_TIMES].float().view(b, w).masked_fill(~visible, 0.0)
    token = self.root_waypoint_encoder(value) + self.root_waypoint_embedding + self._time_tokens(wp_times)
    tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
    pads.append(~visible)

    # Object: sensed history (never dropped), keyframe and past keyframes, shape.
    obj = td[OBJECT_HISTORY].float().view(b, cfg.object_history_steps, 9)
    tokens.append(
      self.object_pose_encoder(obj) + self.object_type_embeddings[0]
      + self._time_tokens(self._object_offsets.expand(b, -1))
    )  # fmt: skip
    pads.append(torch.zeros(b, cfg.object_history_steps, dtype=torch.bool, device=device))
    visible = td[KEYFRAME_OBJECT_MASK].float().view(b, 1) > 0.5
    value = td[KEYFRAME_OBJECT].float().view(b, 9).masked_fill(~visible, 0.0)
    remaining = td[KEYFRAME_TIME].float().view(b, 1).masked_fill(~visible, 0.0)
    token = (self.object_pose_encoder(value) + self.object_type_embeddings[1])[:, None] + self._time_tokens(remaining)
    tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
    pads.append(~visible)
    if cfg.keyframe_history:
      h = cfg.keyframe_history
      visible = td[PAST_OBJECT_MASK].float().view(b, h) > 0.5
      value = td[PAST_OBJECT].float().view(b, h, 9).masked_fill(~visible.unsqueeze(-1), 0.0)
      elapsed = td[PAST_OBJECT_TIME].float().view(b, h).masked_fill(~visible, 0.0)
      token = self.object_pose_encoder(value) + self.object_type_embeddings[1] + self._time_tokens(elapsed)
      tokens.append(token.masked_fill(~visible.unsqueeze(-1), 0.0))
      pads.append(~visible)
    if cfg.use_shape:
      points = td[SHAPE].float().view(b, cfg.object_points, 3)
      shape = self.object_shape_projection(self.object_point_mlp(points).amax(dim=1))
      tokens.append((shape + self.object_type_embeddings[2])[:, None])
      pads.append(torch.zeros(b, 1, dtype=torch.bool, device=device))

    out = self.cond_encoder(torch.cat(tokens, dim=1), src_key_padding_mask=torch.cat(pads, dim=1))
    return out[:, current]

  # -------------------------------------------------------------------- head

  def _head_x0(self, feat: torch.Tensor, a_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    cond = feat + self.time_mlp(sinusoidal_time_embedding(t, self.cfg.time_embed_dim))
    return self.head(a_t, cond)

  def x0_pred(self, td: TensorDict, a_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return self._head_x0(self.encode_cond(td), a_t, t)

  def head_x0(self, feat: torch.Tensor, a_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The head's x0 prediction (B, D) at the noisy action ``a_t`` and flow time ``t`` (B, 1),
    given the condition feature ``feat`` (``encode_cond``)."""
    return self._head_x0(feat, a_t, t)

  def sample(self, feat: torch.Tensor, a: torch.Tensor, steps: int | None = None) -> torch.Tensor:
    """The Euler sampler from the start ``a`` (already scaled; t = 0 is noise, 1 the
    action) over ``steps`` (default ``num_denoise_steps``) equal steps, given the
    condition feature ``feat``. Differentiable (``forward`` wraps it in no_grad)."""
    b = feat.shape[0]
    n = max(int(steps or self.cfg.num_denoise_steps), 1)
    dt = 1.0 / n
    for step in range(n):
      t = torch.full((b, 1), step * dt, device=feat.device)
      x0 = self._head_x0(feat, a, t)
      a = a + (x0 - a) / max(1.0 - step * dt, dt) * dt
    return a

  @torch.no_grad()
  def forward(self, td: TensorDict, steps: int | None = None) -> torch.Tensor:
    """Sample an action: the Euler sampler from ``td[INIT_NOISE]`` (else N(0, I))
    times ``init_noise_scale``; the HOI recipe passes zeros."""
    feat = self.encode_cond(td)
    b = feat.shape[0]
    if INIT_NOISE in td.keys():
      a = td[INIT_NOISE].float().clone()
    else:
      a = torch.randn(b, self.cfg.action_dim, device=feat.device)
    return self.sample(feat, a * self.cfg.init_noise_scale, steps)

  def act(self, td: TensorDict, noise_scale: float = 0.0, steps: int | None = None) -> torch.Tensor:
    """The sampler from ``noise_scale`` x N(0, I): zero noise (deterministic) by default;
    1 is the noise the flow-matching loss trains from. ``steps`` overrides ``num_denoise_steps``."""
    td = td.clone(False)
    shape = (td.batch_size[0], self.cfg.action_dim)
    dev = td[PROPRIO].device
    td[INIT_NOISE] = torch.zeros(shape, device=dev)
    if noise_scale > 0:  # forward() multiplies by init_noise_scale
      td[INIT_NOISE] = torch.randn(shape, device=dev) * (noise_scale / self.cfg.init_noise_scale)
    return self(td, steps)

  def flow_times(self, shape: tuple[int, ...], device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Flow times of the training loss: logit-normal (``time_logit_mean``, ``time_logit_std``)."""
    cfg = self.cfg
    return torch.sigmoid(cfg.time_logit_mean + cfg.time_logit_std * torch.randn(shape, device=device, generator=generator))

  def sample_losses(
    self, feat: torch.Tensor, actions: torch.Tensor, noise: torch.Tensor, t: torch.Tensor
  ) -> torch.Tensor:
    """Per-sample flow-matching x0 losses of ``actions`` (B, D) at the B x N pairs of
    ``noise`` (B, N, D) and times ``t`` (B, N, 1): the squared x0 error, mean over the
    action dims, (B, N). No condition dropout: FPO's likelihood surrogate."""
    b, n, d = noise.shape
    a_t = (1.0 - t) * noise + t * actions[:, None]
    x0 = self._head_x0(
      feat[:, None].expand(b, n, feat.shape[-1]).reshape(b * n, -1), a_t.reshape(b * n, d), t.reshape(b * n, 1)
    )
    return (x0.view(b, n, d) - actions[:, None]).square().mean(-1)

  def loss(
    self, td: TensorDict, target: torch.Tensor, generator: torch.Generator | None = None
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Flow-matching x0 loss on teacher actions; condition dropout on the mask keys."""
    cfg = self.cfg
    td = td.clone(False)
    drop = cfg.train_condition_dropout
    if drop > 0:
      for key in cfg.condition_mask_keys:
        if key in td.keys():
          mask = td[key]
          keep = torch.rand(mask.shape, device=mask.device, generator=generator) >= drop
          td[key] = mask * keep
    b = target.shape[0]
    noise = torch.randn(target.shape, device=target.device, generator=generator)
    t = self.flow_times((b, 1), target.device, generator)
    a_t = (1.0 - t) * noise + t * target
    x0 = self.x0_pred(td, a_t, t)
    loss = (x0 - target).square().mean()
    return loss, {"loss": loss.detach(), "x0_err": (x0 - target).norm(dim=-1).mean().detach()}
