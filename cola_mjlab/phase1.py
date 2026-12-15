"""Phase 1 locomotion objective, evaluated before mjlab resets or resamples."""

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from legged_lab.utils.stillness_reward import zero_velocity_command_stillness


class Phase1Command(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Reserve a quarter of non-standing samples for pure lateral travel.
        r = torch.rand(len(env_ids), device=env_ids.device)
        ids = env_ids[(r < 0.25) & ~self.is_standing_env[env_ids]]
        self.vel_command_b[ids, 0] = 0
        self.vel_command_b[ids, 2] = 0
        y = self.vel_command_b[ids, 1]
        self.vel_command_b[ids, 1] = torch.copysign(0.25 + 0.5 * y.abs(), y)


class Phase1CommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return Phase1Command(self, env)


def configure(cfg):
    cfg.curriculum.pop("command_vel", None)
    cmd = cfg.commands["twist"] = Phase1CommandCfg(**vars(cfg.commands["twist"]))
    cmd.resampling_time_range = (4.0, 4.0)
    cmd.rel_standing_envs = 0.3
    cmd.rel_forward_envs = cmd.rel_heading_envs = 0.0
    cmd.heading_command = False
    cmd.ranges.heading = None
    cmd.ranges.lin_vel_x = (-0.75, 1.05)
    cmd.ranges.lin_vel_y = (-0.5, 0.5)
    cmd.ranges.ang_vel_z = (-1.2, 1.2)
    cfg.rewards = {k: cfg.rewards[k] for k in ("dof_pos_limits", "self_collisions")}
    cfg.rewards["locomotion"] = RewardTermCfg(func=locomotion, weight=1.0)


def planar_tracking(target, actual):
    speed = target.norm(dim=1)
    error = (target - actual).norm(dim=1)
    # Extra mjlab shaping. Standing earns zero progress, overshooting loses credit.
    progress = (speed - error).clamp(min=-0.5) * (speed > 0.1)
    return speed, error, progress


def locomotion(env):
    p = env.cola_population
    d = p.robot.data
    cmd = env.command_manager.get_command("twist")
    vel = quat_apply_inverse(yaw_quat(d.root_link_quat_w), d.root_link_lin_vel_w)
    speed, error, progress = planar_tracking(cmd[:, :2], vel[:, :2])
    yaw_error = (cmd[:, 2] - d.root_link_ang_vel_w[:, 2]).abs()
    sensor = env.scene["feet_ground_contact"].data
    contact = sensor.current_contact_time > 0
    single = contact.sum(1) == 1
    moving = speed + cmd[:, 2].abs() > 0.1
    duration = torch.where(contact, sensor.current_contact_time, sensor.current_air_time)
    slip = d.body_link_lin_vel_w[:, p.feet, :2].norm(dim=2)
    rate = (env.action_manager.action - env.action_manager.prev_action).square()
    height = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    height_error = (height - p.body_height[:, 0]).abs()
    loose = (height_error - 0.02).clamp_min(0)
    pos, ori, goal = p.hand_state()
    distance = (pos - goal[:, :, :3]).norm(dim=2)
    angle = 2 * torch.acos(torch.nn.functional.cosine_similarity(ori, goal[:, :, 3:], dim=2).abs().clamp_max(1))
    still = zero_velocity_command_stillness(
        d.root_link_lin_vel_b,
        d.root_link_ang_vel_b,
        d.joint_vel,
        env.action_manager.action,
        env.action_manager.prev_action,
        cmd,
        std=0.5,
        command_threshold=1e-3,
    )

    def spacing(ids, low, high):
        gap = (d.body_link_pos_w[:, ids[0]] - d.body_link_pos_w[:, ids[1]]).norm(dim=1)
        return (low - gap).relu() + (gap - high).relu()

    force = sensor.force
    stumble = (force[:, :, :2].norm(dim=2) > 5 * force[:, :, 2].abs()).any(1)
    impact = (force[:, :, 2].norm(dim=1) - 500).clamp(0, 400)
    forward = quat_apply(d.body_link_quat_w[:, p.feet], p.forward)
    local = quat_apply_inverse(d.root_link_quat_w[:, None].expand(-1, 2, -1), forward)
    torso = d.body_link_quat_w[:, p.torso]
    torso_up = 1 - 2 * torso[:, 1:3].square().sum(1)
    ankle = d.joint_pos[:, p.ankles]
    limits = d.soft_joint_pos_limits[:, p.ankles]
    terminated = env.termination_manager.terminated
    terms = {
        "xy": 1.8 * torch.exp(-4 * error.square()),
        "progress": 4 * progress,
        "yaw": 3 * torch.exp(-4 * yaw_error.square()),
        "vertical": -d.root_link_lin_vel_b[:, 2].square(),
        "tilt_rate": -0.05 * d.root_link_ang_vel_b[:, :2].square().sum(1),
        "tilt": -d.projected_gravity_b[:, :2].square().sum(1),
        "torso": -2 * (1 - torso_up.square()),
        "waist_roll": -4 * d.joint_pos[:, p.waist_roll].abs(),
        "ankle_limit": -((limits[:, :, 0] - ankle).relu() + (ankle - limits[:, :, 1]).relu()).sum(1),
        "foot_heading": -0.1 * (local[:, :, 1].abs() - 0.2).relu().sum(1),
        "foot_force": -0.003 * impact - 2.0 * stumble,
        "energy": -0.001 * (d.qfrc_actuator * d.joint_vel).abs().sum(1),
        "acc": -2.5e-7 * d.joint_acc.square().sum(1),
        "action_rate": -0.01 * (rate.sum(1) + rate[:, p.ankles].sum(1)),
        "termination": -200.0 * terminated,
        "fly": -1.0 * ~contact.any(1),
        "stance": 0.18 * duration.amin(1).clamp_max(0.4) * single * moving,
        "slip": -0.25 * (slip * contact).sum(1),
        "spacing": -2 * spacing(p.feet, 0.2, 0.42) - spacing(p.knees, 0.18, 0.4),
        "still": 0.2 * still,
        "height": 1.5 * torch.exp(-16 * loose) - loose,
        "hands": torch.exp(-16 * distance).sum(1) + torch.exp(-16 * angle).sum(1),
    }
    move = speed > 0.1
    projection = (vel[:, :2] * cmd[:, :2]).sum(1) / speed.clamp_min(0.1)
    p.metrics = {
        "Motion/target_mps": (speed, move),
        "Motion/projected_mps": (projection, move),
        "Motion/lateral_projected_mps": (projection, move & (cmd[:, 0] == 0)),
        "Motion/error_mps": (error, move),
        "Motion/single_support": (single, move),
        "Motion/still_drift_mps": (vel[:, :2].norm(dim=1), cmd.norm(dim=1) <= 1e-3),
        "Motion/yaw_error_rad_s": (yaw_error, None),
        "Motion/height_error_m": (height_error, None),
        "Motion/hand_error_m": (distance.mean(1), None),
        "Motion/terminations_per_step": (terminated, None),
    }
    p.metrics.update({"Reward/" + k: (v, None) for k, v in terms.items()})
    return sum(terms.values())
