"""MuJoCo-Warp scene and manager configuration for fixed-bar COLA."""

from __future__ import annotations

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.viewer import ViewerConfig

from cola_mjlab.mdp import apply_human_bar_wrench, bar_state, bar_velocity_tracking

BAR_MASS_KG = 2.4
BAR_CENTER = (0.2, 0.0, 0.924)
BAR_HALF_LENGTH = 0.4


def _bar_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="carried_object", pos=BAR_CENTER)
  body.add_freejoint(name="freejoint")
  body.add_geom(
    name="bar",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(0.01, BAR_HALF_LENGTH, 0.01),
    mass=BAR_MASS_KG,
    rgba=(0.46, 0.49, 0.53, 1.0),
    friction=(0.8, 0.02, 0.002),
  )
  body.add_site(name="left_grip", pos=(0.0, BAR_HALF_LENGTH, 0.0))
  body.add_site(name="right_grip", pos=(0.0, -BAR_HALF_LENGTH, 0.0))
  return spec


def _attach_bar_to_hands(spec: mujoco.MjSpec) -> None:
  """Connect the two bar endpoints to G1 wrist sites in the scene spec."""
  for side, wrist, grip in (
    ("left", "left_wrist_yaw_link", "left_grip"),
    ("right", "right_wrist_yaw_link", "right_grip"),
  ):
    wrist_body = spec.body(f"robot/{wrist}")
    wrist_body.add_site(name=f"{side}_grip", size=0.008)
    spec.add_equality(
      name=f"{side}_bar_connection",
      type=mujoco.mjtEq.mjEQ_CONNECT,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      name1=f"{side}_grip",
      name2=f"bar/{grip}",
      solref=(0.004, 1.0),
    )


def unitree_g1_cola_env_cfg(play: bool = False):
  """Build a 29-DoF G1 carrying a 2.4 kg bar with a simulated human partner."""
  cfg = unitree_g1_flat_env_cfg(play=play)
  robot = cfg.scene.entities["robot"]
  robot.init_state.joint_pos.update(
    {
      ".*_elbow_joint": 0.737,
      "left_shoulder_pitch_joint": -0.266,
      "right_shoulder_pitch_joint": -0.266,
      "left_shoulder_roll_joint": 0.871,
      "right_shoulder_roll_joint": -0.871,
      "left_shoulder_yaw_joint": 0.265,
      "right_shoulder_yaw_joint": -0.265,
      "left_wrist_pitch_joint": 0.041,
      "right_wrist_pitch_joint": 0.041,
    }
  )
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.0, 0.0),
    "yaw": (0.0, 0.0),
  }
  cfg.scene.entities["bar"] = EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=BAR_CENTER,
      joint_pos={},
      joint_vel={},
    ),
    spec_fn=_bar_spec,
  )
  cfg.events["reset_bar"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
      "velocity_range": {},
      "asset_cfg": SceneEntityCfg("bar"),
    },
  )
  cfg.scene.spec_fn = _attach_bar_to_hands
  cfg.sim.njmax = 600
  cfg.sim.nconmax = 200
  cfg.sim.contact_sensor_maxmatch = 128
  cfg.events["apply_human_bar_wrench"] = EventTermCfg(
    func=apply_human_bar_wrench,
    mode="step",
    params={
      "command_name": "twist",
      "bar_mass_kg": BAR_MASS_KG,
      "target_height_m": BAR_CENTER[2],
      "velocity_kp": 8.0,
      "height_kp": 40.0,
      "height_kd": 18.0,
      "max_horizontal_force_n": 30.0,
      "max_vertical_force_n": 40.0,
    },
  )
  cfg.observations["actor"].terms["bar_state"] = ObservationTermCfg(
    func=bar_state,
    params={"bar_mass_kg": BAR_MASS_KG},
  )
  cfg.observations["critic"].terms["bar_state"] = ObservationTermCfg(
    func=bar_state,
    params={"bar_mass_kg": BAR_MASS_KG},
  )
  cfg.rewards["bar_velocity_tracking"] = RewardTermCfg(
    func=bar_velocity_tracking,
    weight=0.5,
    params={"command_name": "twist", "std": 0.7},
  )
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="torso_link",
  )
  cfg.scene.num_envs = 1024
  if play:
    cfg.scene.num_envs = 1
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
  return cfg
