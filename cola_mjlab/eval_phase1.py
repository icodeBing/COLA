"""Compare Phase 1 mean actions on identical fixed-command trials."""

import argparse

import torch

from rsl_rl.modules import MLP

from .learning import BASE
from .population import Population
from .train import load

COMMANDS = [(0, 0, 0), (0.5, 0, 0), (1, 0, 0), (-0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0), (0, 0, 0.5), (0, 0, -0.5)]


@torch.no_grad()
def evaluate(path, seed, trials):
    checkpoint = load(path)
    if checkpoint["phase"] != 1:
        raise ValueError("Expected a Phase 1 checkpoint")
    net = MLP(1110, 29, BASE, "elu").cuda().eval()
    net.load_state_dict({k[4:]: v for k, v in checkpoint["actor_state_dict"].items() if k.startswith("mlp.")})
    cmd = torch.tensor(COMMANDS, device="cuda").repeat_interleave(trials, 0)
    p = Population(1, "none", len(cmd), seed, "cuda:0", play=True)
    try:
        p.body_height.fill_(0.78)
        p.frames["actor"][:, :, :3] = cmd[:, None]
        p.frames["actor"][:, :, 3] = 0.78
        live = torch.ones(len(cmd), device="cuda", dtype=torch.bool)
        yaw = torch.zeros_like(cmd[:, 0])
        dt = p.env.step_dt
        warmup = round(1 / dt)
        data = p.robot.data
        for t in range(warmup + round(5 / dt)):
            p.env.command_manager.get_command("twist").copy_(cmd)
            p.frames["actor"][:, -1, :3] = cmd
            if t == warmup:
                start = data.root_link_pos_w[:, :2].clone()
            _, _, done, _ = p.step(net(p.get_observations()["actor"]))
            live &= ~done.bool()
            if t >= warmup:
                yaw += data.root_link_ang_vel_w[:, 2] * dt
        delta = data.root_link_pos_w[:, :2] - start
        values = torch.cat((delta, delta / 5, yaw[:, None] / 5), 1)
        print(path, "command (vx,vy,wz) | survived | dx dy vx vy wz (survivor means)")
        for command, mask, rows in zip(COMMANDS, live.split(trials), values.split(trials)):
            result = [round(x, 3) for x in rows[mask].mean(0).tolist()] if mask.any() else "no survivors"
            print(command, f"{int(mask.sum())}/{trials}", result)
    finally:
        p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=64)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Expected a positive number of trials")
    for path in args.checkpoints:
        evaluate(path, args.seed, args.trials)
