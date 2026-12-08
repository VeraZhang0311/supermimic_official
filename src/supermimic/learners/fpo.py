"""FPO++ objective for a flow-matching policy (arXiv 2602.02481; reference code
github.com/amazon-far/fpo-control, ``isaaclab_fpo/algorithms/fpo.py``).

A flow policy has no tractable likelihood; FPO uses the flow-matching loss of an action
as its surrogate. At collection, every action gets ``N`` (time, noise) pairs and their
per-sample losses ``l_old`` under the collecting policy; an update recomputes them
(``l_new``) and treats ``rho_i = exp(l_old_i - l_new_i)`` as the likelihood ratio of
each pair (FPO++'s per-sample ratio, no averaging before the exponential). The
surrogate is ASPO: PPO's clipped objective for positive advantages, SPO's
``rho A - |A| / (2 eps) (rho - 1)^2`` for the rest, averaged over actions and pairs.
Both losses are clamped above (``loss_clamp``), and the log ratio too in the forward
pass only (``diff_clamp``, straight-through gradient), as in the reference.

This module holds only the math (no environment); ``supermimic.student.fpo`` runs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


@dataclass
class FpoCfg:
  """FPO++ fine-tuning of the DAgger student; defaults are the user's choices (2026-12-07)
  and the reference's motion-tracking settings where those leave a gap."""

  num_steps: int = 24
  """Env steps per world and iteration."""
  train_denoise_steps: int = 50
  """Euler steps of the collecting sampler (evaluation keeps the model's 6)."""
  train_noise_scale: float = 1.0
  """Flow init noise of the collecting sampler (evaluation: 0)."""
  samples_per_action: int = 16
  """(time, noise) pairs per action, drawn and scored at collection."""
  ratio_loss: Literal["x0", "velocity"] = "x0"
  """The per-pair flow loss of the ratio: the x0 error (the student's training loss) or the
  velocity error, the x0 error / (1 - t) (the reference's loss, which weights the pairs near
  the action far more)."""
  ratio_times: Literal["logit_normal", "uniform"] = "logit_normal"
  """Flow times of the pairs: the student's logit-normal, or uniform on [0.005, 0.995] (the reference's)."""
  trust_region: Literal["aspo", "ppo", "spo"] = "aspo"
  clip: float = 0.01
  loss_clamp: float = 3.0
  """Upper clamp of both flow-matching losses (reference tracking config: 3)."""
  diff_clamp: float = 3.0
  """Upper clamp of ``l_old - l_new`` in the forward pass (straight-through; reference: 3)."""
  advantage_clamp: float = 5.0
  """|advantage| bound after the rollout-wide normalization (reference tracking: 5)."""
  epochs: int = 5
  num_minibatches: int = 4
  chunk_size: int = 2048
  """Gradient-accumulation chunk of an actor minibatch (memory only)."""
  gamma: float = 0.99
  lam: float = 0.95
  actor_lr: float = 1e-5
  critic_lr: float = 1e-4
  weight_decay: float = 1e-4
  betas: tuple[float, float] = (0.9, 0.95)
  max_grad_norm: float = 1.0
  critic_warmup: int = 150
  """Iterations at the start that fit only the critic (the actor frozen)."""
  bf16: bool = True
  """bf16 autocast for the condition encoder only; the head and the losses stay fp32."""
  action_perturb_std: float = 0.0
  """Gaussian noise on the executed (and stored) actions; the reference's tracking config uses 0.1."""
  caps_weight: float = 0.0
  """Switch (0 = off): CAPS temporal smoothness, ``caps_weight`` x mean squared change of the
  zero-noise action between consecutive steps of an episode (gradient through the
  evaluation sampler)."""
  caps_pairs: int = 2048
  """Step pairs per actor minibatch for the CAPS term."""
  teacher_weight: float = 0.0
  """Switch (0 = off): ``teacher_weight`` x the DAgger flow-matching loss on the teacher's
  labels of the collected states."""
  shuffle_advantages: bool = False
  """Diagnostic: permute the advantages over the rollout, so the update has no signal left;
  tells signal-driven from noise-driven policy change."""
  negate_advantages: bool = False
  """Diagnostic: flip the advantages' sign, so the update follows the signal downhill; if the
  signal is real, this degrades the policy much faster than ``shuffle_advantages``."""
  probe_rows: int = 1024
  """Monitor (0 = off): rollout rows re-sampled before and after each actor update, with the
  same noise, for how far the actions moved (``shift_*``) and how much the per-pair losses
  changed by flow time (``dloss_*``)."""


def clamp_ste(x: torch.Tensor, max: float) -> torch.Tensor:  # noqa: A002
  """``x.clamp(max=max)`` in the forward pass, identity gradient."""
  return x + (x.clamp(max=max) - x).detach()


def fpo_surrogate(
  old_loss: torch.Tensor, new_loss: torch.Tensor, advantages: torch.Tensor, cfg: FpoCfg
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Per-element surrogate loss (to minimize), (B, N), and detached ratio statistics.

  ``old_loss`` / ``new_loss`` (B, N) are the per-pair flow-matching losses, ``advantages``
  (B,) the normalized, clamped advantages."""
  old = old_loss.clamp(max=cfg.loss_clamp)
  new = new_loss.clamp(max=cfg.loss_clamp)
  log_ratio = clamp_ste(old - new, cfg.diff_clamp)
  ratio = torch.exp(log_ratio)
  a = advantages[:, None].expand_as(ratio)
  ppo = torch.maximum(-a * ratio, -a * ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip))
  spo = -(ratio * a - a.abs() / (2.0 * cfg.clip) * (ratio - 1.0).square())
  if cfg.trust_region == "ppo":
    loss = ppo
  elif cfg.trust_region == "spo":
    loss = spo
  elif cfg.trust_region == "aspo":
    loss = torch.where(a > 0, ppo, spo)
  else:
    raise ValueError(f"unknown trust region {cfg.trust_region!r}")
  with torch.no_grad():
    r = ratio.detach()
    stats = {
      "ratio_dev": (r - 1.0).abs().mean(),
      "clip_fraction": ((r - 1.0).abs() > cfg.clip).float().mean(),
      "approx_kl": ((r - 1.0) - log_ratio.detach()).mean(),
      "cfm_loss": new_loss.detach().mean(),
      "loss_clamped": (new_loss.detach() > cfg.loss_clamp).float().mean(),
    }
  return loss, stats


def normalize_advantages(advantages: torch.Tensor, clamp: float) -> torch.Tensor:
  """Zero mean, unit std over the whole rollout, then clamped to ``[-clamp, clamp]``."""
  out = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
  return out.clamp(-clamp, clamp)


T_MIN, T_MAX = 0.005, 0.995


def uniform_flow_times(shape: tuple[int, ...], device, generator: torch.Generator | None = None) -> torch.Tensor:
  """Flow times uniform on ``[T_MIN, T_MAX]`` (the reference's pairs; t = 1 is the action)."""
  return T_MIN + (T_MAX - T_MIN) * torch.rand(shape, device=device, generator=generator)


def pair_loss(x0_loss: torch.Tensor, t: torch.Tensor, kind: str) -> torch.Tensor:
  """The ratio's per-pair loss (B, N) from the per-pair x0 loss and its times (B, N, 1):
  ``x0`` as is, ``velocity`` divided by (1 - t)^2 (the velocity error of an x0 model is its
  x0 error / (1 - t))."""
  if kind == "x0":
    return x0_loss
  if kind == "velocity":
    return x0_loss / (1.0 - t.squeeze(-1)).clamp(min=1.0 - T_MAX).square()
  raise ValueError(f"unknown ratio loss {kind!r}")


PROBE_T_BINS = ((0.0, 0.5, "noisy"), (0.5, 0.9, "mid"), (0.9, 1.0, "clean"))


def probe_shift(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor], t: torch.Tensor) -> dict[str, float]:
  """How far an update moved the policy on a probe of rollout rows (same rows, same noise):
  ``shift_a0`` / ``shift_sample``, the mean squared change per action dim of the deployed
  (zero-noise) and the collecting sampler's actions; ``dloss_<x0|vel>_<bin>``, the mean
  |change| of the per-pair losses (= |log ratio|) of the stored actions at uniform flow
  times ``t`` (P, K, 1), by bin (noisy t < 0.5, mid, clean t >= 0.9)."""
  out = {
    "shift_a0": float((after["a0"] - before["a0"]).square().mean()),
    "shift_sample": float((after["sample"] - before["sample"]).square().mean()),
  }
  dl = (after["x0_loss"] - before["x0_loss"]).abs()
  dv = (pair_loss(after["x0_loss"], t, "velocity") - pair_loss(before["x0_loss"], t, "velocity")).abs()
  tt = t.squeeze(-1)
  for lo, hi, name in PROBE_T_BINS:
    mask = (tt >= lo) & (tt < hi)
    if bool(mask.any()):
      out[f"dloss_x0_{name}"] = float(dl[mask].mean())
      out[f"dloss_vel_{name}"] = float(dv[mask].mean())
  return out


def mlp_dims(state: dict[str, torch.Tensor]) -> tuple[int, tuple[int, ...], int]:
  """``(input, hidden, output)`` widths of a ``supermimic.models.build_mlp`` state dict
  (its Linear layers are the 2-D ``<index>.weight`` entries)."""
  linear = sorted(int(k.split(".")[0]) for k, v in state.items() if k.endswith(".weight") and v.ndim == 2)
  shapes = [tuple(state[f"{i}.weight"].shape) for i in linear]  # (out, in)
  if not shapes:
    raise ValueError("no Linear layer in the state dict")
  return shapes[0][1], tuple(s[0] for s in shapes[:-1]), shapes[-1][0]


def widen_first_layer(state: dict[str, torch.Tensor], extra: int) -> dict[str, torch.Tensor]:
  """``state`` with ``extra`` zero input columns appended to the first Linear layer, so
  the widened network computes the same function whatever the new inputs."""
  first = min(int(k.split(".")[0]) for k, v in state.items() if k.endswith(".weight") and v.ndim == 2)
  key = f"{first}.weight"
  out = dict(state)
  w = state[key]
  out[key] = torch.cat([w, w.new_zeros(w.shape[0], extra)], dim=1)
  return out


def load_teacher_critic(path: str, extra_inputs: int, device: str) -> tuple[nn.Sequential, int]:
  """The teacher run's ``critic.pt`` (a ``build_mlp`` critic) with ``extra_inputs`` new
  zero-weight input columns after its own; returns the critic and its own input width."""
  from supermimic.models import build_mlp

  state = torch.load(path, map_location=device, weights_only=True)
  width, hidden, out = mlp_dims(state)
  critic = build_mlp(width + extra_inputs, hidden, out).to(device)
  critic.load_state_dict(widen_first_layer(state, extra_inputs))
  return critic, width
