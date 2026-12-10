"""Q_WM: the teacher's world model and critic as an action-value for the student.

  Q_WM(s, a) = sum_{k<H} gamma^k alive_k r_k + gamma^H alive_H V(s_H)
  s_0 = s,  a_0 = a,  a_k = teacher(s_k) for k >= 1,  s_{k+1} = f_WM(s_k, a_k)

the teacher's BPTT objective (``ActorCriticPolicyLearner``) from one state with its first
action given: the world model's rewards, soft-termination survival (``alive``, survival
masking), and the teacher run's ``critic.pt`` at the last state, clamped at ``v_max``.

After ``a`` the teacher acts: the imagined states have no student inputs, and the critic is
the teacher's value. So ``Q_WM`` estimates the teacher's ``Q(s, a)`` under the world model.
``continuation_grad`` says whether ``dQ/da`` flows through the teacher's later actions (the
total derivative, as in the teacher's training and ``tools/hoi/wm_grad_trust.py``) or holds
them fixed.

Everything here is frozen: the dynamics and sim-context statistics of the teacher
checkpoint's ``world_model.pt``, its EMA actor (``Teacher``) and ``critic.pt``. The start
state is read from the env right before the student's action, as the teacher runner stores
its replay (``start``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.fpo import load_teacher_critic, mlp_dims
from supermimic.models import Dynamics
from supermimic.utils.helpers import extract_action_scale_offset

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.student.teacher import Teacher

START_KEYS = ("state", "prev_action", "prev_cmd", "sim_ctx", "motion_time")
"""The ``WorldModelEnv.reset`` inputs of a start state (``prev_cmd`` only with the in-flight command)."""


@dataclass
class WorldModelQCfg:
  """The teacher's objective; the defaults are the teacher runs' (H 32, gamma 0.99, survival
  masking, termination softness 0.05)."""

  horizon: int = 32
  gamma: float = 0.99
  survival_masking: bool = True
  termination_softness: float = 0.05
  continuation_grad: bool = True
  """dQ/da through the teacher's later actions (total derivative); False holds them fixed."""


def imagine_q(
  wm_env, actor, critic, start: TensorDict, action: torch.Tensor, horizon: int, gamma: float,
  survival: bool, v_max: float, continuation_grad: bool = True,
) -> torch.Tensor:  # fmt: skip
  """``Q_WM(s, a)`` (B,) of a closed-loop imagined rollout from ``start`` whose first action
  is ``action``; differentiable in ``action``."""
  if horizon < 1:
    raise ValueError("Q_WM needs at least one imagined step")
  obs = wm_env.reset(start)
  ret, alive, p = 0.0, 1.0, None
  a = action
  for k in range(horizon):
    if k > 0:
      a = actor(obs)
      if not continuation_grad:
        a = a.detach()
    obs, r, p = wm_env.step(a)
    ret = ret + gamma**k * alive * r
    if survival:
      alive = alive * (1 - p)
  v = critic(obs["critic"]).clamp(max=v_max).squeeze(-1)
  return ret + gamma**horizon * v * (alive if survival else 1 - p)


def dynamics_layout(state: dict[str, torch.Tensor], rep_dim: int, num_actions: int, ctx_dim: int) -> tuple[tuple[int, ...], bool]:
  """Hidden widths and in-flight-command input of a saved ``Dynamics``, from its MLP."""
  mlp = {k[len("mlp.") :]: v for k, v in state.items() if k.startswith("mlp.")}
  width, hidden, _ = mlp_dims(mlp)
  base = rep_dim + num_actions + ctx_dim
  if width not in (base, base + num_actions):
    raise ValueError(f"dynamics input {width} is neither {base} nor {base + num_actions} (+ in-flight command)")
  return hidden, width == base + num_actions


class WorldModelQ:
  def __init__(self, env: RslRlVecEnvWrapper, teacher: Teacher, checkpoint: str, cfg: WorldModelQCfg, device: str):
    ckpt = Path(checkpoint)
    self.env, self.cfg, self.device = env, cfg, device
    raw = env.unwrapped
    rep, ctx = teacher.rep, teacher.sim_context
    bundle = torch.load(ckpt / "world_model.pt", map_location=device, weights_only=False)
    hidden, prev_command = dynamics_layout(bundle["dynamics"], rep.rep_state_dim, env.num_actions, ctx.output_dim)
    scale, offset = extract_action_scale_offset(env)
    self.dynamics = Dynamics(
      rep, env.num_actions, ctx.output_dim, scale, offset, hidden_dims=hidden, prev_command=prev_command
    ).to(device)
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.critic, _ = load_teacher_critic(str(ckpt / "critic.pt"), 0, device)
    for module in (self.dynamics, self.critic):
      module.eval().requires_grad_(False)
    self.actor = teacher.actor  # frozen, eval
    self.sim_context = ctx
    self.wm = WorldModelEnv(
      dynamics=self.dynamics, representation=rep, env=env, batch_size=env.num_envs, replay_buffer=None,
      task_specs=[teacher.task], history_length=1, termination_softness=cfg.termination_softness, device=device,
    )  # fmt: skip
    self.v_max = self.wm.max_step_reward / (1 - cfg.gamma)
    self.cmd = raw.command_manager.get_term("motion")
    print(
      f"[INFO] Q_WM from {ckpt}: dynamics {hidden}, in-flight command {prev_command}, H {cfg.horizon}, "
      f"gamma {cfg.gamma}, v_max {self.v_max:.2f}, continuation grad {cfg.continuation_grad}",
      flush=True,
    )

  @property
  def keys(self) -> tuple[str, ...]:
    return tuple(k for k in START_KEYS if k != "prev_cmd" or self.dynamics.prev_command)

  @torch.no_grad()
  def start(self, obs: TensorDict) -> dict[str, torch.Tensor]:
    """The world model's start state of every world, read before this step's action: the
    full state, the previous raw action, the command in flight, the sim context and the
    clip frame (the teacher runner's replay fields)."""
    raw = self.env.unwrapped
    prev_action = raw.action_manager.action.clone()
    out = {
      "state": obs["full_state"].clone(), "prev_action": prev_action,
      "sim_ctx": self.sim_context.read(raw), "motion_time": self.cmd.time_steps.clone(),
    }  # fmt: skip
    if self.dynamics.prev_command:
      out["prev_cmd"] = self._in_flight_command(prev_action)
    return out

  def _in_flight_command(self, prev_action: torch.Tensor) -> torch.Tensor:
    """As ``SuperMimicRunner._in_flight_command``: the previous action's command, or right
    after a reset the held pose (proc space, with the encoder bias)."""
    raw = self.env.unwrapped
    am = raw.action_manager
    term = am.get_term(am.active_terms[0])
    held = term._entity.data.joint_pos_biased[:, term._target_ids]
    just_reset = (raw.episode_length_buf == 0).unsqueeze(-1)
    return torch.where(just_reset, held, self.dynamics.proc(prev_action))

  def q(self, start: TensorDict, action: torch.Tensor) -> torch.Tensor:
    c = self.cfg
    return imagine_q(
      self.wm, self.actor, self.critic, start, action, c.horizon, c.gamma, c.survival_masking, self.v_max,
      c.continuation_grad,
    )  # fmt: skip

  def value_and_grad(self, start: TensorDict, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``Q_WM(s, a)`` (B,) and ``dQ/da`` (B, A) at ``action`` (held fixed: no graph to the policy)."""
    a = action.detach().float().requires_grad_(True)
    with torch.enable_grad():
      q = self.q(start, a)
      (g,) = torch.autograd.grad(q.sum(), a)
    return q.detach(), g
