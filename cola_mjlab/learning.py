"""COLA networks using mjlab's installed RSL-RL PPO and rollout storage."""

import torch
import torch.distributed as dist
from rsl_rl.models import MLPModel
from torch import nn

from rsl_rl.algorithms import PPO
from rsl_rl.modules import MLP
from rsl_rl.storage import RolloutStorage

BASE = (512, 256, 128)
RESIDUAL = (512, 256, 256)
STUDENT = (1024, 512, 256, 256)


class Residual(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.critic = output == 1
        self.base = MLP(1160 if self.critic else 1110, output, BASE, "elu").requires_grad_(False)
        self.delta = MLP(1360 if self.critic else 1310, output, RESIDUAL, "elu")
        for layer in self.delta:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.01)
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.delta[-1].weight)

    def locomotion(self, x):
        frames = x.reshape(x.shape[0], 10, -1)
        common = frames[:, :, :111]
        if self.critic:
            common = torch.cat((common, frames[:, :, -5:]), 2)
        return self.base(common.flatten(1))

    def forward(self, x):
        return self.locomotion(x) + self.delta(x)


def ppo(phase, obs, checkpoint, steps, device):
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(
        obs,
        groups,
        "actor",
        29,
        hidden_dims=BASE,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=BASE)
    if phase == 2:
        for model, key, out in ((actor, "actor", 29), (critic, "critic", 1)):
            model.mlp = Residual(out)
            if checkpoint["phase"] == 1:
                source = checkpoint[key + "_state_dict"]
                model.mlp.base.load_state_dict({k[4:]: v for k, v in source.items() if k.startswith("mlp.")})
        actor.distribution.requires_grad_(False)
        if checkpoint["phase"] == 1:
            actor.distribution.std_param.data.copy_(checkpoint["actor_state_dict"]["distribution.std_param"])
    multi = None
    if dist.is_initialized():
        multi = {"global_rank": dist.get_rank(), "world_size": dist.get_world_size()}
    storage = RolloutStorage("rl", len(obs), steps, obs, [29], device)
    alg = PPO(
        actor,
        critic,
        storage,
        learning_rate=1e-4 if phase == 2 else 0.001,
        entropy_coef=0.005,
        schedule="adaptive",
        device=device,
        multi_gpu_cfg=multi,
    )
    if checkpoint and checkpoint["phase"] == phase:
        alg.load(checkpoint, None, True)
        alg.learning_rate = alg.optimizer.param_groups[0]["lr"]
    if multi:
        alg.broadcast_parameters()
    return alg


class Distillation:
    """Student rollouts with privileged labels, including locomotion-only routing."""

    def __init__(self, checkpoint, device):
        self.teacher = Residual(29).to(device).requires_grad_(False).eval()
        self.student = MLP(2800, 29, STUDENT, "elu").to(device)
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=0.001)
        if checkpoint["phase"] == 2:
            self.teacher.load_state_dict(
                {k[4:]: v for k, v in checkpoint["actor_state_dict"].items() if k.startswith("mlp.")}
            )
        else:
            self.teacher.load_state_dict(checkpoint["teacher"])
            self.student.load_state_dict(checkpoint["student"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if dist.is_initialized():
            for p in self.student.state_dict().values():
                dist.broadcast(p, src=0)
        self.samples = []

    @torch.no_grad()
    def act(self, obs):
        x = obs["teacher"]
        base = self.teacher.locomotion(x)
        # The current frame's physical mass is zero only in the no-object scene.
        target = torch.where(x[:, -7:-6] == 0, base, base + self.teacher.delta(x))
        self.samples.append((obs["student"], target.clamp(-15, 15)))
        mean = self.student(obs["student"])
        return mean + 0.1 * torch.randn_like(mean)

    def update(self):
        losses = []
        for _ in range(2):
            for start in range(0, len(self.samples), 15):
                x, y = zip(*self.samples[start : start + 15])
                loss = nn.functional.mse_loss(self.student(torch.cat(x)), torch.cat(y))
                self.optimizer.zero_grad()
                loss.backward()
                if dist.is_initialized():
                    for p in self.student.parameters():
                        dist.all_reduce(p.grad)
                        p.grad.div_(dist.get_world_size())
                self.optimizer.step()
                losses.append(loss.detach())
        self.samples.clear()
        return {"behavior": torch.stack(losses).mean().item()}

    def save(self):
        return {
            "student": self.student.state_dict(),
            "teacher": self.teacher.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
