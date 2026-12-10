"""QF3's actor update for a flow-matching policy, with the world model as its critic.

QF3 (arXiv 2610.08789, "Fast Flow RL with Filtered Q-Gradients") trains a flow policy with
flow matching on replay actions plus the critic's action gradient, taken through a one-step,
clipped prediction of the flow's output (project page qf3-rl.github.io):

  x_t = (1 - t) eps + t a,  u = a - eps                         (t = 0 noise, t = 1 action)
  a_hat = x_t + (1 - t) (u + clip(v_theta - u, -alpha, alpha))
  L = -Q(s, a_hat) + lambda ||v_theta - u||^2

``a`` is the flow-matching target (QF3: the replay action). Since ``x_t + (1 - t) u = a``,
``a_hat - a = (1 - t) clip(v_theta - u, -alpha, alpha)``: every coordinate of the critic's
query stays within ``(1 - t) alpha`` of ``a``, and a saturated coordinate passes no Q gradient.

The student's head predicts the action itself (x0 parameterization, ``x0 = x_t + (1 - t) v``),
so ``v_theta - u = (x0 - a) / (1 - t)`` and the prediction is
``a_hat = a + clip(x0 - a, -(1 - t) alpha, (1 - t) alpha)`` (``clipped_prediction``).

Here ``Q`` is ``Q_WM`` of the teacher's world model (``supermimic.student.wm_q``). The Q term
enters as the surrogate ``-(g . a_hat)`` with ``g = dQ/da`` at ``a_hat`` computed apart
(``q_surrogate``): its gradient equals that of ``-Q(s, a_hat)``, and ``g`` can be reshaped
(``transform_q_grad``) before it reaches the policy.

This module holds only the math (no environment); ``supermimic.student.qf3`` runs it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass
class Qf3Cfg:
  """QF3 fine-tuning of the DAgger student with the teacher's world model as the critic."""

  # ---- collection
  num_steps: int = 4
  """Env steps per world and iteration."""
  collect_noise_scale: float = 1.0
  """Flow init noise of the executed actions (evaluation: 0)."""
  collect_steps: int | None = None
  """Euler steps of the executed actions; None: the model's ``num_denoise_steps`` (6)."""

  # ---- replay
  replay_capacity: int = 131072
  replay_device: str = "cuda"

  # ---- actor update
  updates_per_iteration: int = 2
  batch_size: int = 8192
  """Rows per actor step: half from the rollout just collected, half from the replay ring."""
  chunk_size: int = 2048
  """Gradient-accumulation chunk of an actor step (memory only)."""
  target: Literal["buffer", "teacher"] = "buffer"
  """Flow-matching target and centre of the clip: the executed (replay) action, as QF3, or
  the teacher's label of the state."""
  clip_alpha: float = 1.0
  """QF3's per-coordinate clip on ``v_theta - u`` (velocity units); the query stays within
  ``(1 - t) clip_alpha`` of the target. QF3 does not report its value."""
  fm_weight: float = 1.0
  """lambda: weight of the flow-matching term. QF3 does not report its value."""
  fm_loss: Literal["x0", "velocity"] = "x0"
  """The flow-matching term: the x0 error (the student's DAgger loss) or QF3's velocity
  error, the x0 error / (1 - t)^2."""
  q_weight: float = 1.0
  """Weight of the Q term (0: flow matching alone, a control)."""
  q_grad: Literal["none"] = "none"
  """How ``dQ/da`` is reshaped before it reaches the policy (``transform_q_grad``); open."""

  # ---- optimizer
  actor_lr: float = 1e-5
  weight_decay: float = 1e-4
  betas: tuple[float, float] = (0.9, 0.95)
  max_grad_norm: float = 1.0
  bf16: bool = True
  """bf16 autocast for the condition encoder only; the head, the losses and the WM stay fp32."""


def clipped_prediction(x0: torch.Tensor, target: torch.Tensor, t: torch.Tensor, alpha: float) -> torch.Tensor:
  """QF3's one-step clipped prediction for an x0-parameterized head: ``target`` plus the
  head's x0 offset from it, clipped per coordinate to ``(1 - t) alpha``. Gradient flows
  to ``x0`` only where the clip does not bind."""
  bound = (1.0 - t) * alpha
  return target + torch.maximum(torch.minimum(x0 - target, bound), -bound)


def fm_loss(x0: torch.Tensor, target: torch.Tensor, t: torch.Tensor, form: str) -> torch.Tensor:
  """Per-row flow-matching loss (B,), mean over the action dims: the x0 error, or the
  velocity error ``|v - u|^2 = |x0 - target|^2 / (1 - t)^2``."""
  err = (x0 - target).square()
  if form == "velocity":
    err = err / (1.0 - t).clamp(min=1e-3).square()
  elif form != "x0":
    raise ValueError(f"unknown flow-matching loss {form!r}")
  return err.mean(-1)


def transform_q_grad(g: torch.Tensor, mode: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """``dQ/da`` (B, A) as it reaches the policy, and its monitors.

  The place to decide how the world model's action gradient is trusted (its tail is heavy:
  see docs/hoi_student_qf3.md). Only ``none`` (unchanged) exists so far."""
  if mode != "none":
    raise ValueError(f"unknown q_grad mode {mode!r}")
  return g, {}


def q_surrogate(a_hat: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
  """Per-row ``-(g . a_hat)`` (B,): with ``g = dQ/da`` at ``a_hat`` held fixed, its gradient
  with respect to ``a_hat`` is ``-g``, that of ``-Q(s, a_hat)``."""
  return -(g.detach() * a_hat).sum(-1)


def grad_stats(g: torch.Tensor) -> dict[str, float]:
  """Monitors of the per-row action-gradient norms: median, 90th percentile, max / median."""
  norm = g.detach().float().norm(dim=-1)
  med = norm.median().clamp(min=1e-12)
  return {
    "q_grad_median": float(med),
    "q_grad_p90": float(norm.quantile(0.9)),
    "q_grad_max_over_median": float(norm.max() / med),
  }
