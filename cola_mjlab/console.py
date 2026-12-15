"""Plain-text training summaries for SSH and redirected logs."""

from datetime import timedelta


def summary(phase, metrics, *, iteration, start, count, steps, collection, learning, elapsed, full):
    width = 80
    completed = iteration - start + 1
    remaining = count - completed
    title = f"Phase {phase} | Learning iteration {iteration + 1}/{start + count}"
    lines = ["#" * width, title.center(width).rstrip(), ""]

    def row(label, value):
        lines.append(f"{label:>39}: {value}")

    row("Total steps this run", f"{steps:,}")
    row("Steps per second", f"{metrics['Train/steps_per_second']:,.0f}")
    row("Collection time", f"{collection:.3f}s")
    row("Learning time", f"{learning:.3f}s")
    row("Learning rate", f"{metrics['Train/learning_rate']:.3e}")
    if "Train/action_std" in metrics:
        row("Mean action std", f"{metrics['Train/action_std']:.3f}")
    for key, value in metrics.items():
        if key.startswith("Loss/"):
            row("Mean " + key[5:] + " loss", f"{value:.4f}")

    for side in ("left", "right", "none"):
        if f"{side}/episodes" not in metrics:
            continue
        prefix = "" if phase == 1 else side + "/"
        row(prefix + "Mean step reward", f"{metrics[side + '/step_reward']:.4f}")
        row(prefix + "Completed episodes", f"{metrics[side + '/episodes']:.0f}")
        if metrics[side + "/episodes"]:
            row(prefix + "Mean reward", f"{metrics[side + '/return']:.2f}")
            row(prefix + "Mean episode length", f"{metrics[side + '/length']:.2f}")

    for key, value in metrics.items():
        if key.startswith(("Teacher/", "Motion/")) or (full and key.startswith("Reward/")):
            row(key, f"{value:.3e}" if 0 < abs(value) < 0.0001 else f"{value:.4f}")

    lines.append("-" * width)
    row("Iteration time", f"{collection + learning:.3f}s")
    row("Time elapsed", timedelta(seconds=int(elapsed)))
    row("ETA", timedelta(seconds=round(elapsed * remaining / completed)))
    return "\n".join(lines) + "\n"
