"""The frozen privileged teacher: its EMA actor on the env's own observations.

Built without a ``SuperMimicRunner`` (no replay buffer, no world-model training):
the representation, the sim context (mean / scale from the checkpoint's
``world_model.pt``) and a ``MultiEncoderAE`` with the HOI defaults, loaded
strictly from ``actor_ema.pt``. Its inputs are those of the runner's
``_build_sim_obs_td`` in ``rep_state`` mode: the noise-free rep state, the
869-d HOI goal window from ``cmd.time_steps`` and the object-identity context.
``act_and_critic_obs`` also gives the input of the run's critic (FPO++ fine-tuning of the student).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from supermimic.models import MultiEncoderAE
from supermimic.representations import create_representation
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import TasksCfg, build_actor_obs_td, resolve_task_specs
from supermimic.utils.helpers import extract_action_scale_offset, unpack_obs_dims

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper
  from tensordict import TensorDict


@dataclass
class TeacherCfg:
  """The teacher's architecture (the HOI defaults its run used)."""

  checkpoint: str = ""
  """Directory with actor_ema.pt and world_model.pt (e.g. .../eval_checkpoints/iter_003250)."""
  latent_dim: int = 64
  hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  latent_bc_weight: float = 0.1
  slot_mix: dict[str, float] = field(default_factory=lambda: {"motion": 1.0, "velocity": 0.0})


class Teacher:
  def __init__(self, env: RslRlVecEnvWrapper, cfg: TeacherCfg, device: str):
    raw = env.unwrapped
    ckpt = Path(cfg.checkpoint)
    bundle = torch.load(ckpt / "world_model.pt", map_location=device, weights_only=False)
    scale, offset = extract_action_scale_offset(env)
    dyn = bundle["dynamics"]
    if not (
      torch.allclose(dyn["action_scale"].flatten().to(device), scale.flatten())
      and torch.allclose(dyn["action_offset"].flatten().to(device), offset.flatten())
    ):
      raise ValueError(f"{ckpt}: the teacher's action scale / offset differ from the env's (action contract)")
    self.sim_context = SimContext.from_env(raw)
    self.sim_context.load_state_dict(bundle["sim_context"])
    obs = env.get_observations()
    full_dim, self.num_goals = unpack_obs_dims(obs)
    default = raw.scene["robot"].data.default_joint_pos[0].to(device)
    self.rep = create_representation(
      "hoi_gencoord", full_dim, env.num_actions, raw.step_dt, raw.cfg.decimation, default, actor_obs_mode="rep_state"
    ).to(device)
    self.rep.bind(raw, self.sim_context)
    cols = self.rep.context_columns
    self.context_columns = cols
    self.actor = MultiEncoderAE(
      obs_dim=self.rep.rep_state_dim,
      action_dim=env.num_actions,
      task_specs=resolve_task_specs(TasksCfg(), self.rep, self.num_goals, device),
      slot_mix=cfg.slot_mix,
      latent_dim=cfg.latent_dim,
      hidden_dims=cfg.hidden_dims,
      latent_bc_weight=cfg.latent_bc_weight,
      history_length=1,
      context_dim=0 if cols is None else cols.stop - cols.start,
    ).to(device)
    self.actor.load_state_dict(torch.load(ckpt / "actor_ema.pt", map_location=device, weights_only=False))
    self.actor.eval().requires_grad_(False)
    self.task = self.actor.task_specs[0]
    self.env = env

  @torch.no_grad()
  def act(self, obs: TensorDict) -> torch.Tensor:
    """The teacher's action for every world, from the env's observation ``obs``
    (no_grad, not inference_mode: the labels become training targets)."""
    return self.act_and_critic_obs(obs, critic=False)[0]

  @torch.no_grad()
  def act_and_critic_obs(self, obs: TensorDict, critic: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``act`` and, with ``critic``, the input of the teacher run's critic (``critic.pt``)
    as its PPO runner builds it: the rep state, the world-model goal at ``cmd.time_steps``
    and the sim context (one representation pass for both)."""
    raw = self.env.unwrapped
    cmd = raw.command_manager.get_term("motion")
    full = obs["full_state"]
    rep_state, aux = self.rep.represent(full), self.rep.extract_aux_state(full)
    sim_ctx = self.sim_context.read(raw)
    sensor = self.rep.compute_actor_sensor(rep_state, sim_ctx, aux_state=aux, sim_actor_obs=None, noisy=False)
    goal = self.task.extract_training_goal(cmd.motion, cmd.time_steps, aux)
    cols = self.context_columns
    td = build_actor_obs_td({"motion": goal}, sensor.unsqueeze(1), context=None if cols is None else sim_ctx[:, cols])
    critic_obs = None
    if critic:
      wm_goal, _ = self.rep.compute_wm_goal(cmd.motion, cmd.time_steps, aux)
      critic_obs = torch.cat([rep_state, wm_goal, sim_ctx], dim=-1)
    return self.actor(td), critic_obs
