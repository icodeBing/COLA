"""Train or replay COLA with mjlab. Invoke with python -P -m cola_mjlab.train."""

import argparse
import gc
import math
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from .console import summary
from .learning import Distillation, ppo
from .population import Population

SIDES = ("left", "right", "none")
DIMS = {1: {"actor": 1110, "critic": 1160}, 2: {"actor": 1310, "critic": 1360}, 3: {"student": 2800, "teacher": 1310}}


def layout(phase, n, rank, world):
    if phase == 1:
        return [("none", n)]
    if world == 8:
        return [(SIDES[0 if rank < 3 else 1 if rank < 6 else 2], n)]
    if n % 8:
        raise ValueError("Mixed populations require --num-envs divisible by 8")
    return [(side, n * w // 8) for side, w in zip(SIDES, (3, 3, 2))]


def tensorboard(stack, path, port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    child = subprocess.Popen(
        [
            str(Path(sys.executable).with_name("tensorboard")),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--logdir",
            str(path),
            "--reload_interval",
            "2",
        ]
    )
    stack.callback(child.wait)
    stack.callback(child.terminate)
    url = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))
    for _ in range(60):
        if child.poll() is not None:
            break
        try:
            with client.open(url + "/data/logdir", timeout=1):
                print("TensorBoard", url, flush=True)
                return
        except URLError:
            time.sleep(0.25)
    raise RuntimeError("TensorBoard unavailable")


def collect(envs, phase):
    obs = [e.get_observations() for e in envs]
    batch = {k: torch.cat([o[k] for o in obs]) for k in DIMS[phase]}
    return TensorDict(batch, batch_size=[sum(e.num_envs for e in envs)])


def policy(phase, obs, checkpoint, device):
    if phase == 3:
        return Distillation(checkpoint, device)
    return ppo(phase, obs, checkpoint, 24, device)


def run_phase(args, phase, path, checkpoint, rank, world, device, stack):
    sizes = layout(phase, args.num_envs, rank, world)
    envs = []
    for i, (side, n) in enumerate(sizes):
        env = Population(phase, side, n, args.seed + rank * 10 + i, device)
        stack.callback(env.close)
        envs.append(env)
    obs = collect(envs, phase)
    shapes = {k: v.size(1) for k, v in obs.items()}
    if shapes != DIMS[phase]:
        raise ValueError(shapes)
    print(f"phase={phase} rank={rank} scenes={sizes} obs={shapes}", flush=True)
    alg = policy(phase, obs, checkpoint, device)
    start = checkpoint["iter"] + 1 if checkpoint and checkpoint["phase"] == phase else 0
    count = args.iterations[phase - 1]
    if rank == 0:
        writer = stack.enter_context(SummaryWriter(str(path), flush_secs=2))
        writer.add_text("config", str(vars(args)))
    returns = torch.zeros(args.num_envs, device=device)
    lengths = torch.zeros_like(returns)
    began = time.monotonic()
    for it in range(start, start + count):
        t = time.monotonic()
        # Per-population return, length and completion counts across ranks.
        motion = None
        stats = torch.zeros(3, 5, device=device)
        with torch.no_grad():
            for _ in range(24):
                actions = alg.act(obs)
                transitions = [env.step(a) for env, a in zip(envs, actions.split([n for _, n in sizes]))]
                obs = collect(envs, phase)
                reward = torch.cat([row[1] for row in transitions])
                done = torch.cat([row[2] for row in transitions])
                if phase != 3:
                    timeout = torch.cat([row[3]["time_outs"] for row in transitions])
                    alg.process_env_step(obs, reward, done, {"time_outs": timeout})
                if phase == 1:
                    terms = envs[0].metrics
                    ones = torch.ones_like(reward)
                    pairs = torch.stack(
                        [
                            torch.stack((x, ones)) if mask is None else torch.stack((x * mask, mask))
                            for x, mask in terms.values()
                        ]
                    ).sum(-1)
                    motion = pairs if motion is None else motion + pairs
                returns += reward
                lengths += 1
                offset = 0
                for side, n in sizes:
                    s = slice(offset, offset + n)
                    stats[SIDES.index(side)] += torch.stack(
                        (
                            (returns[s] * done[s]).sum(),
                            (lengths[s] * done[s]).sum(),
                            done[s].sum(),
                            reward[s].sum(),
                            reward.new_tensor(n),
                        )
                    )
                    offset += n
                returns *= 1 - done
                lengths *= 1 - done
            if phase != 3:
                alg.compute_returns(obs)
        collected = time.monotonic()
        losses = alg.update()
        if world > 1:
            dist.all_reduce(stats)
            if motion is not None:
                dist.all_reduce(motion)
            vals = torch.tensor(list(losses.values()), device=device)
            dist.all_reduce(vals)
            losses = dict(zip(losses, (vals / world).tolist()))
        if not torch.isfinite(stats).all() or not all(map(math.isfinite, losses.values())):
            raise FloatingPointError(f"non-finite training statistics at {it}")
        if rank == 0:
            updated = time.monotonic()
            metrics = {"Loss/" + k: v for k, v in losses.items()}
            if motion is not None:
                for key, (total, count_samples) in zip(terms, motion.tolist()):
                    if count_samples:
                        metrics[key] = total / count_samples
            if phase == 2:
                metrics["Teacher/actor_residual_rms"] = (
                    alg.actor.mlp.delta(obs["actor"]).detach().square().mean().sqrt().item()
                )
                metrics["Teacher/critic_residual_rms"] = (
                    alg.critic.mlp.delta(obs["critic"]).detach().square().mean().sqrt().item()
                )
            metrics["Train/learning_rate"] = alg.optimizer.param_groups[0]["lr"]
            batch_steps = 24 * args.num_envs * world
            metrics["Train/steps_per_second"] = batch_steps / (updated - t)
            if phase != 3:
                metrics["Train/action_std"] = alg.actor.distribution.std_param.detach().mean().item()
            for side, (total, length, num, reward, steps) in zip(SIDES, stats.tolist()):
                if steps:
                    metrics[side + "/step_reward"] = reward / steps
                    metrics[side + "/episodes"] = num
                if num:
                    metrics[side + "/return"] = total / num
                    metrics[side + "/length"] = length / num
            for k, v in metrics.items():
                writer.add_scalar(k, v, it)
            if (it - start + 1) % args.log_interval == 0 or it in (start, start + count - 1):
                print(
                    summary(
                        phase,
                        metrics,
                        iteration=it,
                        start=start,
                        count=count,
                        steps=batch_steps * (it - start + 1),
                        collection=collected - t,
                        learning=updated - collected,
                        elapsed=updated - began,
                        full=args.log_full,
                    ),
                    flush=True,
                )
            if (it + 1) % args.save_every == 0 or it == start + count - 1:
                dest = path / f"model_{it}.pt"
                temp = dest.with_suffix(".tmp")
                torch.save(dict(alg.save(), phase=phase, iter=it, format="cola-mjlab-v1"), temp)
                temp.replace(dest)
                print("Saved", dest, flush=True)
                if phase == 3:
                    torch.jit.script(alg.student).save(str(path / "student.jit"))
    if world > 1:
        dist.barrier()
    return path / f"model_{start + count - 1}.pt"


def load(path):
    if path is None:
        return None
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "cola-mjlab-v1":
        raise ValueError("Expected a COLA mjlab phase checkpoint. Velocity and fixed-bar PPO are incompatible.")
    return data


def play(args, device, stack):
    import viser
    from mjlab.viewer import ViserPlayViewer

    ckpt = load(args.checkpoint)
    phase = ckpt["phase"]
    env = Population(phase, "none" if phase == 1 else args.side, 1, args.seed, device, play=True)
    stack.callback(env.close)
    alg = policy(phase, collect([env], phase), ckpt, device)
    server = viser.ViserServer(host="127.0.0.1", port=args.viser_port)
    stack.callback(server.stop)

    def act(obs):
        if phase == 3:
            return alg.student(obs["student"])
        return alg.actor(TensorDict(obs, batch_size=[1]))

    ViserPlayViewer(env, act, viser_server=server).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["1", "2", "3", "all", "play"], default="all")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--iterations", nargs="+", type=int, default=[10000, 8000, 16000], metavar="N")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=1, help="Print every N iterations, plus first and last")
    parser.add_argument("--log-full", action="store_true", help="Include individual reward terms in the terminal")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tb-port", type=int, default=0)
    parser.add_argument("--viser-port", type=int, default=8080)
    parser.add_argument("--side", choices=SIDES, default="left")
    args = parser.parse_args()
    if len(args.iterations) == 1 and args.phase in ("1", "2", "3"):
        args.iterations *= 3
    if len(args.iterations) != 3:
        parser.error("Use one count for a single training phase or three counts for all phases")
    if min(*args.iterations, args.num_envs, args.save_every, args.log_interval) < 1:
        parser.error("Counts must be positive")
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    device = f"cuda:{int(os.getenv('LOCAL_RANK', '0'))}"
    torch.cuda.set_device(device)
    with ExitStack() as stack:
        if args.phase == "play":
            if world != 1 or not args.checkpoint:
                parser.error("play requires one process and --checkpoint")
            return play(args, device, stack)
        ckpt = load(args.checkpoint)
        if args.phase == "all":
            phases = range(ckpt["phase"] + 1 if ckpt else 1, 4)
            if not phases:
                parser.error("Already at phase 3")
        else:
            phase = int(args.phase)
            if (ckpt and ckpt["phase"] not in (phase - 1, phase)) or (not ckpt and phase != 1):
                parser.error("Supply --checkpoint from the previous phase or the same phase to resume")
            phases = [phase]
        for p in phases:
            layout(p, args.num_envs, rank, world)
        root = args.log_dir or Path("logs/cola_mjlab") / datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        if world > 1:
            dist.init_process_group("nccl", device_id=torch.device(device))
            stack.callback(dist.destroy_process_group)
            paths = [str(root)]
            dist.broadcast_object_list(paths, src=0)
            root = Path(paths[0])
        if rank == 0:
            root.mkdir(parents=True, exist_ok=False)
            if args.tb_port:
                tensorboard(stack, root, args.tb_port)
        for phase in phases:
            with ExitStack() as resources:
                dest = run_phase(args, phase, root / f"phase{phase}", ckpt, rank, world, device, resources)
            gc.collect()
            torch.cuda.empty_cache()
            if phase != phases[-1]:
                ckpt = load(dest)


if __name__ == "__main__":
    main()
