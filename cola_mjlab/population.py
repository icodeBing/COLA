"""Static COLA scenes, substep partner control and episode-local histories."""

import math
from functools import partial
from types import SimpleNamespace

import mujoco
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.velocity.mdp.observations import foot_contact
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul, yaw_quat

from legged_lab.utils.bar_controller import BarController, target_vector_from_yaw
from legged_lab.utils.bar_geometry import centered_bar_teacher_observation
from legged_lab.utils.static_population import static_no_object_privileged_tail

from . import phase1
from .config.g1.env_cfgs import unitree_g1_cola_env_cfg

CENTER = (0.298, 0.0, 0.924)
GAINS = SimpleNamespace(
    height_kp=800.0,
    height_kd=35.0,
    height_force_limit=300.0,
    height_target_rate_limit=0.2,
    velocity_kp=30.0,
    velocity_ki=60.0,
    velocity_kd=0.10,
    horizontal_force_limit=100.0,
    integral_force_limit=15.0,
    derivative_cutoff_hz=20.0,
    velocity_target_slew_limit=2.0,
    velocity_error_deadband=0.005,
    gravity_magnitude=9.81,
    yaw_kp=40.0,
    yaw_kd=4.0,
    yaw_torque_limit=10.0,
    yaw_target_rate_limit=math.pi / 4,
)


def bar_spec():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="carried_object", pos=CENTER)
    body.add_freejoint(name="freejoint")
    body.add_geom(
        name="bar",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.005, 0.8, 0.005),
        mass=1.0,
        rgba=(0.85, 0.45, 0.1, 1.0),
        contype=0,
        conaffinity=0,
    )
    return spec


def attach(spec, fixed):
    for side, sign in (("left", 1), ("right", -1)):
        wrist = spec.body(f"robot/{side}_wrist_yaw_link")
        wrist.add_site(
            name=side,
            pos=(0.098224, -sign * 0.028773, 0.000021),
            quat=(0.707127, sign * 0.707086, -0.000087, sign * 0.000048),
            size=0.006,
        )
        spec.body("bar/carried_object").add_site(name=side + "_grip", pos=(0, sign * 0.148656, 0), size=0.006)
        spec.add_equality(
            name=side + "_attachment",
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            type=mujoco.mjtEq.mjEQ_WELD if side == fixed else mujoco.mjtEq.mjEQ_CONNECT,
            name1=side,
            name2=side + "_grip",
            solref=(0.008, 1.0),
        )


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_load(env, env_ids):
    idx = env.scene["bar"].indexing.body_ids[0]
    mass = torch.empty(len(env_ids), device=env.device).uniform_(0.8, 4.0)
    model = env.sim.model
    model.body_inertia[env_ids, idx] *= (mass / model.body_mass[env_ids, idx])[:, None]
    model.body_mass[env_ids, idx] = mass


def scene(side, n, seed, play):
    cfg = unitree_g1_cola_env_cfg(play)
    robot = cfg.scene.entities["robot"].init_state
    robot.pos = (0.0, 0.0, 0.80)
    robot.joint_pos = {
        ".*_hip_pitch_joint": -0.20,
        ".*_knee_joint": 0.42,
        ".*_ankle_pitch_joint": -0.23,
        "left_wrist_roll_joint": -math.pi / 2,
        "right_wrist_roll_joint": math.pi / 2,
    }
    cfg.scene.num_envs = n
    cfg.seed = seed
    cfg.sim.mujoco.timestep = 0.0025
    cfg.decimation = 8
    cfg.actions["joint_pos"].scale = 0.25
    cfg.events.pop("apply_human_bar_wrench")
    cfg.rewards.pop("bar_velocity_tracking")
    for group in cfg.observations.values():
        group.terms.pop("bar_state", None)
    if side == "none":
        del cfg.scene.entities["bar"]
        cfg.scene.spec_fn = None
        del cfg.events["reset_bar"]
    else:
        bar = cfg.scene.entities["bar"]
        bar.spec_fn = bar_spec
        bar.init_state.pos = CENTER
        cfg.scene.spec_fn = partial(attach, fixed=side)
        cfg.events["load"] = EventTermCfg(func=randomize_load, mode="reset")
    return cfg


class Population(RslRlVecEnvWrapper):
    """One physical scene per population. The viewer consumes the same history as training."""

    def __init__(self, phase, side, n, seed, device, play=False):
        self.phase, self.side = phase, side
        cfg = scene(side, n, seed, play)
        if phase == 1:
            phase1.configure(cfg)
        if phase == 3:
            cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)
            cfg.commands["twist"].heading_command = False
            cfg.commands["twist"].ranges.heading = None
            cfg.commands["twist"].rel_heading_envs = 0.0
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
        super().__init__(env)
        self.robot = env.scene["robot"]
        self.bar = env.scene["bar"] if side != "none" else None
        self.wrists = [self.robot.find_bodies(f"{s}_wrist_yaw_link")[0][0] for s in ("left", "right")]
        self.pose = torch.tensor(
            [0.298, 0.149, 0.13, 0.707, -0.707, 0, 0, 0.298, -0.149, 0.13, 0.707, 0.707, 0, 0], device=device
        ).repeat(n, 1)
        self.offset = torch.tensor([[0.098224, -0.028773, 0], [0.098224, 0.028773, 0]], device=device).expand(n, -1, -1)
        self.mass = torch.empty(n, device=device)
        self.noisy = torch.empty_like(self.mass)
        self.height = torch.empty_like(self.mass)
        self.yaw = torch.empty_like(self.mass)
        self.delay = torch.empty(n, 1, device=device, dtype=torch.bool)
        self.last = torch.zeros(n, 29, device=device)
        self.frames = {}
        self.noise = torch.tensor([0.05] * 6 + [0.01] * 29 + [0.075] * 29, device=device) * (0 if play else 1)
        self.body_height = torch.full((n, 1), 0.78, device=device)
        if phase == 1:
            env.cola_population = self
            self.feet = self.robot.find_bodies(".*_ankle_roll_link")[0]
            self.knees = self.robot.find_bodies(".*_knee_link")[0]
            self.ankles = self.robot.find_joints(".*_ankle_.*")[0]
            self.torso = self.robot.find_bodies("torso_link")[0][0]
            self.waist_roll = self.robot.find_joints("waist_roll_joint")[0][0]
            self.forward = torch.tensor([1.0, 0.0, 0.0], device=device).expand(n, 2, 3)
            self.waypoints = torch.empty(n, 10, 2, 3, device=device)
            self.rows = torch.arange(n, device=device)

        if self.bar:
            self.controller = BarController(GAINS, num_envs=n, device=device, dt=env.physics_dt)
            self.axis = torch.tensor([0.0, -1.0, 0.0], device=device).expand(n, -1)
            # mjlab calls apply_action once per physics substep, before scene writes.
            apply = env.action_manager.apply_action

            def apply_with_partner():
                apply()
                force, torque = self.controller.compute(
                    requested_height_w=self.height + env.scene.env_origins[:, 2],
                    requested_velocity_xy_w=self.velocity(),
                    requested_yaw_w=self.yaw,
                    bar_mass=self.mass,
                    **self.state(),
                )
                self.bar.write_external_wrench_to_sim(forces=force[:, None], torques=torque[:, None])

            env.action_manager.apply_action = apply_with_partner
        self.reset()

    def state(self):
        d = self.bar.data
        return {
            "center_position_w": d.root_link_pos_w,
            "center_velocity_w": d.root_link_lin_vel_w,
            "bar_vector_w": quat_apply(d.root_link_quat_w, self.axis),
            "angular_velocity_w": d.root_link_ang_vel_w,
        }

    def velocity(self):
        cmd = self.env.command_manager.get_command("twist")
        return quat_apply(yaw_quat(self.robot.data.root_link_quat_w), torch.cat((cmd[:, :2], cmd[:, 2:3] * 0), 1))[
            :, :2
        ]

    def restart(self, ids):
        if not len(ids):
            return

        def sample(lo, hi):
            return torch.empty(len(ids), device=self.device).uniform_(lo, hi)

        self.last[ids] = 0
        self.delay[ids, 0] = sample(0, 1) < 0.5
        self.height[ids] = sample(0.50, 0.90)
        self.yaw[ids] = sample(math.radians(-115), math.radians(-65))
        if self.bar:
            self.mass[ids] = self.env.sim.model.body_mass[ids, self.bar.indexing.body_ids[0]]
            self.controller.reset_gains(ids, randomize=True, scale_range=(0.8, 1.2))
            self.controller.reset(ids, **self.state())
        else:
            self.mass[ids] = sample(0.8, 4.0)
        self.noisy[ids] = self.mass[ids] + sample(-0.5, 0.5)
        if self.phase == 1:
            self.body_height[ids, 0] = sample(0.45, 0.90)
            # Ten body-frame targets with smooth interpolation at 50 Hz.
            points = torch.empty(len(ids), 10, 2, 3, device=self.device).uniform_(-0.1, 0.1)
            points += self.pose.new_tensor([[0.2413, 0.1517, 0.0952], [0.2413, -0.1516, 0.0952]])
            self.waypoints[ids] = points

    def observe(self, ids):
        d = self.robot.data
        cmd = self.env.command_manager.get_command("twist")
        h = self.body_height
        if self.phase == 1:
            t = self.episode_length_buf / 50
            k = t.long() % 10
            alpha = (0.5 - 0.5 * torch.cos(math.pi * t.frac()))[:, None, None]
            self.pose.view(-1, 2, 7)[:, :, :3] = torch.lerp(
                self.waypoints[self.rows, k], self.waypoints[self.rows, (k + 1) % 10], alpha
            )
        motion = cmd if self.phase == 1 else torch.zeros_like(cmd)
        common = torch.cat(
            (
                motion,
                h,
                self.pose,
                d.root_link_ang_vel_b * 0.25,
                d.projected_gravity_b,
                d.joint_pos - d.default_joint_pos,
                d.joint_vel * 0.05,
                self.env.action_manager.action,
            ),
            1,
        )
        actor = common
        if self.phase != 1:
            if self.bar:
                b = self.bar.data
                obj = torch.cat(
                    (
                        b.root_link_pos_w - self.env.scene.env_origins,
                        b.root_link_quat_w,
                        b.root_link_lin_vel_w,
                        b.root_link_ang_vel_w,
                    ),
                    1,
                )
                tail = centered_bar_teacher_observation(
                    obj, self.mass[:, None], self.height[:, None], self.velocity(), target_vector_from_yaw(self.yaw)
                )
            else:
                tail = static_no_object_privileged_tail(self.num_envs, self.device, height_command=h)
            actor = torch.cat((common, tail), 1)
        if self.phase == 3:
            data = {"teacher": actor, "student": torch.cat((common, self.noisy[:, None]), 1)}
        else:
            critic = torch.cat((actor, d.root_link_lin_vel_b, foot_contact(self.env, "feet_ground_contact")), 1)
            data = {"actor": actor, "critic": critic}
        observed = data["student" if self.phase == 3 else "actor"]
        observed[:, 18:82] += self.noise * torch.empty_like(observed[:, 18:82]).uniform_(-1, 1)
        for key, x in data.items():
            x = x.clamp(-100, 100)
            length = 25 if key == "student" else 10
            if key not in self.frames:
                self.frames[key] = x[:, None].repeat(1, length, 1)
            else:
                buf = self.frames[key].roll(-1, 1)
                buf[:, -1] = x
                buf[ids] = x[ids, None]
                self.frames[key] = buf

    def get_observations(self):
        return {k: v.flatten(1) for k, v in self.frames.items()}

    def reset(self):
        _, info = self.env.reset()
        ids = torch.arange(self.num_envs, device=self.device)
        self.restart(ids)
        self.observe(ids)
        return self.get_observations(), info

    def hand_state(self):
        d = self.robot.data
        q = d.body_link_quat_w[:, self.wrists]
        palms = d.body_link_pos_w[:, self.wrists] + quat_apply(q, self.offset)
        root = d.root_link_quat_w[:, None].expand(-1, 2, -1)
        pos = quat_apply_inverse(root, palms - d.root_link_pos_w[:, None])
        ori = quat_mul(quat_conjugate(root), q)
        goal = self.pose.view(-1, 2, 7)
        return pos, ori, goal

    def extra_tracking(self):
        pos, ori, goal = self.hand_state()
        tracking = torch.exp(-40 * (pos - goal[:, :, :3]).square().sum(-1)).mean(1)
        tracking += torch.exp(-5 * (1 - (ori * goal[:, :, 3:]).sum(-1).abs())).mean(1)
        if self.bar:
            state = self.state()
            z = state["center_position_w"][:, 2] - self.env.scene.env_origins[:, 2]
            tracking += torch.exp(-40 * (z - self.height).square())
            tracking += torch.exp(-4 * (state["center_velocity_w"][:, :2] - self.velocity()).square().sum(1))
            tracking += (state["bar_vector_w"] * target_vector_from_yaw(self.yaw)).sum(1)
        return tracking

    def step(self, actions):
        actions = actions.clamp(-100, 100)
        applied = torch.where(self.delay, self.last, actions)
        self.last = actions.clone()
        _, reward, done, info = super().step(applied)
        if self.phase != 1:
            reward = reward + self.env.step_dt * self.extra_tracking() * (1 - done)
        ids = done.nonzero().flatten()
        self.restart(ids)
        self.observe(ids)
        return self.get_observations(), reward, done, info
