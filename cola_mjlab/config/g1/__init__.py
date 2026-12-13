"""Unitree G1 COLA tasks."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import unitree_g1_cola_env_cfg
from .rl_cfg import unitree_g1_cola_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-COLA-FixedBar-Unitree-G1",
  env_cfg=unitree_g1_cola_env_cfg(),
  play_env_cfg=unitree_g1_cola_env_cfg(play=True),
  rl_cfg=unitree_g1_cola_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
