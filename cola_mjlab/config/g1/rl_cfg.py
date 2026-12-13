"""RL configuration for the mjlab COLA G1 task."""

from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg


def unitree_g1_cola_ppo_runner_cfg():
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "cola_g1_fixed_bar"
  cfg.logger = "tensorboard"
  return cfg
