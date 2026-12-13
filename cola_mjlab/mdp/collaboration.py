"""Human-partner force control and load-aware terms for COLA in mjlab."""

from __future__ import annotations

import torch


def _bar(env):
  return env.scene["bar"]


def bar_state(env, bar_mass_kg: float) -> torch.Tensor:
  """Expose bar height, planar/angular velocity, and mass to the policy."""
  bar = _bar(env)
  position = bar.data.root_link_pos_w
  linear_velocity = bar.data.root_link_lin_vel_w
  angular_velocity = bar.data.root_link_ang_vel_w
  mass = torch.full_like(position[:, :1], bar_mass_kg)
  return torch.cat(
    (
      position[:, 2:3] - 0.924,
      linear_velocity,
      angular_velocity,
      mass / 4.0,
    ),
    dim=-1,
  )


def apply_human_bar_wrench(
  env,
  env_ids: torch.Tensor | None,
  command_name: str,
  bar_mass_kg: float,
  target_height_m: float,
  velocity_kp: float,
  height_kp: float,
  height_kd: float,
  max_horizontal_force_n: float,
  max_vertical_force_n: float,
) -> None:
  """Apply a bounded impedance wrench that models a human carrying the bar."""
  del env_ids
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' was not found."
  bar = _bar(env)
  linear_velocity = bar.data.root_link_lin_vel_w
  position = bar.data.root_link_pos_w
  horizontal = velocity_kp * (command[:, :2] - linear_velocity[:, :2])
  horizontal_norm = torch.linalg.vector_norm(horizontal, dim=1, keepdim=True)
  horizontal *= torch.clamp(
    max_horizontal_force_n / horizontal_norm.clamp_min(1e-6), max=1.0
  )
  vertical = (
    bar_mass_kg * 9.81
    + height_kp * (target_height_m - position[:, 2])
    - height_kd * linear_velocity[:, 2]
  ).clamp(-max_vertical_force_n, max_vertical_force_n)
  force = torch.cat((horizontal, vertical.unsqueeze(1)), dim=1).unsqueeze(1)
  torque = torch.zeros_like(force)
  bar.write_external_wrench_to_sim(forces=force, torques=torque)


def bar_velocity_tracking(env, command_name: str, std: float) -> torch.Tensor:
  """Reward the bar for following the partner's planar carrying command."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' was not found."
  velocity = _bar(env).data.root_link_lin_vel_w[:, :2]
  return torch.exp(-torch.sum(torch.square(command[:, :2] - velocity), dim=1) / std**2)
