"""Verify phase transitions in a completed three-phase smoke run."""

import sys
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def check(root):
    states = []
    for phase, tag in enumerate(("Loss/value", "Teacher/actor_residual_rms", "Loss/behavior"), 1):
        path = root / f"phase{phase}"
        events = EventAccumulator(str(path)).Reload()
        assert events.Scalars(tag)
        if phase == 1:
            for metric in (
                "Motion/target_mps",
                "Motion/projected_mps",
                "Motion/error_mps",
                "Reward/progress",
                "Reward/termination",
            ):
                assert events.Scalars(metric)
        if phase > 1:
            for side in ("left", "right", "none"):
                assert events.Scalars(f"{side}/step_reward")
        model = max(path.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        data = torch.load(model, map_location="cpu", weights_only=True)
        assert data["phase"] == phase
        states.append(data)
    base, teacher, student = states
    for key in ("actor_state_dict", "critic_state_dict"):
        for name, value in base[key].items():
            assert torch.equal(value, teacher[key][name.replace("mlp.", "mlp.base.")])
        assert teacher[key]["mlp.delta.6.weight"].abs().max() > 0
    for name, value in student["teacher"].items():
        assert torch.equal(value, teacher["actor_state_dict"]["mlp." + name])
    net = torch.jit.load(str(root / "phase3/student.jit"), map_location="cpu")
    action = net(torch.randn(2, 2800))
    assert action.shape == (2, 29) and torch.isfinite(action).all()
    print("Checked frozen base, residual updates, frozen teacher, student JIT and TensorBoard.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
