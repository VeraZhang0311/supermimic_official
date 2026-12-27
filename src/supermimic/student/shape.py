"""The object's local surface points for arm E's shape token.

The libraries carry each variant's convex collision hulls (object body frame),
not its visual mesh. The surface of their union stands in for the mesh: points
are sampled on every hull face by area, those inside another hull are dropped,
and ProtoMotions' deterministic farthest-point sampling keeps ``count`` of them.
For augmentation ``library_shape_bank`` precomputes further sets per variant, each
from another surface sample and a random FPS start.

With ``normals=True`` every point also carries the outward unit normal of the hull
face it was sampled on (columns 3:6); the points chosen are the same either way.
FPS order matters to the student: the first ``m`` points of a set are themselves
an ``m``-point farthest-point sample (patch centres, keypoints).

``outer=True`` (the simulated camera's candidates) also drops the hull faces where two
hulls of the decomposition meet: they lie inside the object and no camera sees them
(43 % of the large box's points, 19 % of the suitcase's).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from supermimic.hoi.assets import _read_obj
from supermimic.hoi.library import read_variants


SEAM_M = 0.002
"""A face point is on a seam when the point this far outside its face is in another hull
(on all eight objects the same points as those with no free direction, 2026-12-27)."""


def _hull(path: str) -> tuple[np.ndarray, np.ndarray]:
  verts, faces = _read_obj(Path(path))
  return np.asarray(verts, np.float64).reshape(-1, 3), np.asarray(faces, np.int64).reshape(-1, 3)


def _planes(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Outward unit normals and offsets of a convex hull's faces (n . x <= d inside)."""
  n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
  keep = np.linalg.norm(n, axis=1) > 1e-12
  n, f = n[keep] / np.linalg.norm(n[keep], axis=1, keepdims=True), f[keep]
  d = (n * v[f[:, 0]]).sum(1)
  inward = (n @ v.mean(0) - d) > 0  # orient outward from the centroid
  n[inward], d[inward] = -n[inward], -d[inward]
  return n, d


def union_surface_points(
  hull_files: list[str], samples: int = 20000, seed: int = 0, normals: bool = False, outer: bool = False
) -> np.ndarray:
  """Area-weighted samples on the surface of the hulls' union, ``(M, 3)``; with
  ``normals`` ``(M, 6)``, each point's hull-face outward normal in columns 3:6; with
  ``outer`` without the seams between hulls (module doc)."""
  rng = np.random.default_rng(seed)
  hulls = [_hull(p) for p in hull_files]
  planes = [_planes(v, f) for v, f in hulls]
  tris = np.concatenate([v[f] for v, f in hulls])  # (T, 3, 3)
  owner = np.concatenate([np.full(len(f), i) for i, (_, f) in enumerate(hulls)])
  cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
  area = 0.5 * np.linalg.norm(cross, axis=1)
  pick = rng.choice(len(tris), samples, p=area / area.sum())
  r1, r2 = rng.random(samples), rng.random(samples)
  s = np.sqrt(r1)
  t = tris[pick]
  pts = (1 - s)[:, None] * t[:, 0] + (s * (1 - r2))[:, None] * t[:, 1] + (s * r2)[:, None] * t[:, 2]
  inside_other = np.zeros(samples, bool)
  for i, (n, d) in enumerate(planes):
    inside = ((pts @ n.T - d) < -1e-4).all(1)
    inside_other |= inside & (owner[pick] != i)
  if not normals and not outer:
    return pts[~inside_other]
  centroid = np.stack([v.mean(0) for v, _ in hulls])[owner[pick]]
  nrm = cross[pick] / np.linalg.norm(cross[pick], axis=1, keepdims=True)
  outward = ((t[:, 0] - centroid) * nrm).sum(1) >= 0  # convex hull: the face points away from its centroid
  nrm = np.where(outward[:, None], nrm, -nrm)
  keep = ~inside_other
  if outer:
    off = pts + SEAM_M * nrm
    for i, (n, d) in enumerate(planes):
      keep &= ~(((off @ n.T - d) < 0).all(1) & (owner[pick] != i))
  return (np.concatenate([pts, nrm], axis=1) if normals else pts)[keep]


def farthest_point_sample(points: torch.Tensor, count: int = 128, start: int | None = None) -> torch.Tensor:
  """ProtoMotions' deterministic FPS (``envs/hoi/object_observations.py``): it starts at the
  point farthest from the centroid, or with ``start`` at that index (modulo the number of
  distinct points, in ``torch.unique`` order). Columns past the first three (normals) ride
  along: distances use the positions only, and rows are sorted by position first, so the
  points chosen do not depend on them."""
  points = torch.unique(points.float(), dim=0)
  pos = points[:, :3]
  if len(points) < count:
    raise ValueError("FPS needs at least count distinct points")
  selected = torch.empty(count, dtype=torch.long)
  distance = torch.full((len(points),), float("inf"))
  if start is None:
    nxt = (pos - pos.mean(0)).square().sum(-1).argmax()
  else:
    nxt = torch.tensor(int(start) % len(points))
  for i in range(count):
    selected[i] = nxt
    distance = torch.minimum(distance, (pos - pos[nxt]).square().sum(-1))
    distance[selected[: i + 1]] = -1
    nxt = distance.argmax()
  return points[selected].clone()


def library_shape_points(library: str | Path, count: int = 128) -> torch.Tensor:
  """``(num_variants, count, 3)`` local surface points, in the library's variant order."""
  return library_shape_bank(library, count, groups=1)[:, 0]


def shape_point_sets(
  hull_files: list[str], count: int = 128, groups: int = 1, normals: bool = False, outer: bool = False
) -> torch.Tensor:
  """``(groups, count, 3)`` (``normals``: ``(groups, count, 6)``) FPS point sets of one
  object. Set 0 is the deterministic one (surface sample seed 0, FPS from the point
  farthest from the centroid); set g >= 1 takes the surface sample of seed g and starts
  its FPS at a random point."""
  sets = []
  for g in range(groups):
    surface = torch.from_numpy(union_surface_points(list(hull_files), seed=g, normals=normals, outer=outer))
    start = None if g == 0 else int(np.random.default_rng(10_000 + g).integers(1 << 30))
    sets.append(farthest_point_sample(surface, count, start))
  return torch.stack(sets)


def library_shape_bank(
  library: str | Path, count: int = 128, groups: int = 1, normals: bool = False, outer: bool = False
) -> torch.Tensor:
  """``(num_variants, groups, count, 3 | 6)``: ``shape_point_sets`` of every variant, in
  the library's variant order."""
  sets = [shape_point_sets(list(v.hull_files), count, groups, normals, outer) for v in read_variants(library)]
  return torch.stack(sets)
