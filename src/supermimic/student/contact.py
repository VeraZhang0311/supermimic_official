"""Contact labels of a reference library, for the student's contact hints.

For every frame and limb (``model.LIMBS``: the wrist yaw and ankle roll links) the
reference robot state (forward kinematics of the library's root pose and joints) puts
the limb's collision surface next to the reference object pose, and the object's SDF
says how far it is:

  contact   the nearest of the limb's surface points is within ``gap_m`` of the object
  point     where: the object-frame surface points (each limb point moved onto the
            surface along the SDF normal) of the limb points within ``band_m`` of the
            nearest, averaged; zero without contact
  next      the global frame of the limb's next contact in the same clip (this frame if
            in contact now), -1 if none

The limbs' surface points are a farthest-point sample of their collision hulls'
vertices (``supermimic/hoi/assets/g1_collision``): a convex hull's nearest point to an
object is one of its vertices or as near as one.

On a simulated reference (simref) the states are the teacher's simulated ones, so
"within 1 cm" stands in for the simulator's contact force; ``tools/hoi/check_contact_labels.py``
compares the two on the recorded rollouts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from supermimic.hoi.assets import _read_obj
from supermimic.hoi.geometry import ASSET_DIR, sdf_query
from supermimic.student.model import CONTACT_BIN_EDGES, LIMBS
from supermimic.student.shape import farthest_point_sample

LIMB_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
MIRROR = (1, 0, 3, 2)
"""Each limb's counterpart on the other side, in ``LIMBS`` order."""


@dataclass(frozen=True)
class ContactLabelCfg:
  gap_m: float = 0.01
  band_m: float = 0.01
  limb_points: int = 128
  chunk: int = 4096
  """Frames per batch of the label pass."""


DEFAULT_LABELS = ContactLabelCfg()


def limb_surface_points(count: int = 128) -> torch.Tensor:
  """``(4, count, 3)``: per limb in ``LIMBS`` order, a farthest-point sample of its
  collision hulls' vertices in its link frame."""
  manifest = json.loads((ASSET_DIR / "manifest.json").read_text())
  out = []
  for limb in LIMBS:
    part = manifest["parts"][limb]
    if tuple(part["geom_quat"]) != (1.0, 0.0, 0.0, 0.0):
      raise ValueError(f"{limb}: rotated hull mounts are not supported")
    verts = []
    for hull in part["hulls"]:
      v, _ = _read_obj(ASSET_DIR / hull["file"])
      verts.append(np.asarray(v, np.float64).reshape(-1, 3))
    pts = torch.from_numpy(np.concatenate(verts) + np.asarray(part["geom_pos"]))
    out.append(farthest_point_sample(pts, min(count, len(torch.unique(pts.float(), dim=0)))))
  m = min(len(p) for p in out)
  return torch.stack([p[:m] for p in out]).float()


def next_contact(contact: torch.Tensor, clip_end: torch.Tensor) -> torch.Tensor:
  """``(T, L)``: the first frame >= t with ``contact`` before ``clip_end[t]`` (the
  exclusive end of frame t's clip), -1 if none."""
  t = contact.shape[0]
  frames = torch.arange(t, device=contact.device)[:, None].expand_as(contact)
  big = torch.full_like(frames, t)
  idx = torch.where(contact, frames, big)
  nxt = torch.flip(torch.cummin(torch.flip(idx, [0]), dim=0).values, [0])
  return torch.where(nxt < clip_end[:, None], nxt, torch.full_like(nxt, -1))


def onset_bin(seconds: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
  """``CONTACT_BIN_EDGES`` bin of an onset ``seconds`` ahead; ``len(edges)`` (none) when
  not ``valid`` or beyond the last edge."""
  edges = torch.tensor(CONTACT_BIN_EDGES, dtype=seconds.dtype, device=seconds.device)
  b = torch.searchsorted(edges, seconds.contiguous(), right=False)
  return torch.where(valid, b, torch.full_like(b, len(CONTACT_BIN_EDGES)))


def labels_at(
  next_frame: torch.Tensor, point: torch.Tensor, frames: torch.Tensor, dt: float
) -> tuple[torch.Tensor, torch.Tensor]:
  """Labels at global ``frames`` (N,) from the per-frame ``next_frame`` (T, L) and contact
  ``point`` (T, L, 3): the onset bin per limb (N, L) and the object-frame point of that
  limb's next contact (N, L, 3; zero when none within the bins)."""
  nxt = next_frame[frames]
  valid = nxt >= 0
  seconds = (nxt - frames[:, None]).clamp(min=0).float() * dt
  bins = onset_bin(seconds, valid)
  limb = torch.arange(nxt.shape[1], device=nxt.device)
  at = point[nxt.clamp(min=0), limb]  # each limb's own next contact
  return bins, torch.where((bins < len(CONTACT_BIN_EDGES))[..., None], at, 0.0)


class ContactLabels:
  """Per-frame contact of a library's reference (see the module doc), on its device."""

  def __init__(self, lib, motion, fk, body_names: list[str], dt: float, cfg: ContactLabelCfg = DEFAULT_LABELS):
    self.dt = dt
    device = lib.device
    links = torch.tensor([body_names.index(n) for n in LIMB_LINKS], device=device)
    local = limb_surface_points(cfg.limb_points).to(device)  # (L, Q, 3)
    nl, q = local.shape[:2]
    total = motion.root_pos_w.shape[0]
    contact = torch.zeros(total, nl, dtype=torch.bool, device=device)
    point = torch.zeros(total, nl, 3, device=device)
    gap = torch.zeros(total, nl, device=device)
    for lo in range(0, total, cfg.chunk):
      f = torch.arange(lo, min(lo + cfg.chunk, total), device=device)
      pos, quat, _, _ = fk(
        motion.root_pos_w[f], motion.root_quat_w[f], motion.joint_pos[f],
        motion.root_lin_vel_w[f], motion.root_ang_vel_w[f], motion.joint_vel[f],
      )  # fmt: skip
      lpos, lquat = pos[:, links], quat[:, links]  # (n, L, 3 | 4)
      n = len(f)
      world = lpos[:, :, None] + quat_apply(lquat[:, :, None].expand(n, nl, q, 4), local.expand(n, -1, -1, -1))
      oq = lib.object_quat_w[f][:, None, None].expand(n, nl, q, 4)
      obj = quat_apply_inverse(oq, world - lib.object_pos_w[f][:, None, None])
      phi, normal = sdf_query(lib, lib.frame_variant[f], obj.reshape(n, nl * q, 3))
      phi, normal = phi.view(n, nl, q), normal.view(n, nl, q, 3)
      nearest = phi.amin(-1)
      near = (phi <= nearest[..., None] + cfg.band_m).float()
      surface = obj - phi[..., None] * normal
      mean = (surface * near[..., None]).sum(2) / near.sum(2, keepdim=True)
      touch = nearest <= cfg.gap_m
      contact[f], gap[f] = touch, nearest
      point[f] = torch.where(touch[..., None], mean, 0.0)
    ends = motion.motion_ends.to(device)
    frames = torch.arange(total, device=device)
    clip_end = ends[torch.searchsorted(ends, frames, right=True)]
    self.contact, self.point, self.gap = contact, point, gap
    self.next = next_contact(contact, clip_end)

  def at(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``labels_at`` of this library."""
    return labels_at(self.next, self.point, frames, self.dt)


def library_contact_labels(lib, motion, fk, body_names: list[str], dt: float, cfg: ContactLabelCfg = DEFAULT_LABELS):
  """``ContactLabels`` of ``lib``, computed once per library object and settings."""
  cache = lib.__dict__.setdefault("_contact_labels", {})
  key = (cfg, float(dt))
  if key not in cache:
    cache[key] = ContactLabels(lib, motion, fk, body_names, dt, cfg)
  return cache[key]
