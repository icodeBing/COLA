# COLA on mjlab

This port registers `Mjlab-COLA-FixedBar-Unitree-G1` through mjlab's task
entry-point mechanism. It uses the mjlab Unitree G1 model, a floating 2.4 kg
bar with two wrist-attachment constraints, the velocity-tracking PPO runner,
and a bounded impedance wrench that models the human partner. The policy gets
bar height, linear and angular velocity, and mass in its observation. The task
inherits mjlab's G1 contact sensors, flat/rough-terrain scene options, and
MuJoCo-Warp vectorized simulation.

This is a working training baseline for the collaboration scene. It does not
yet reproduce COLA's Isaac Lab residual-teacher, three-population distributed
training, action-delay randomization, or student distillation. The partner
controller updates at the environment control rate, so its command and gains
should be calibrated against the original 400 Hz controller before making
sim-to-sim claims.

## Install into mjlab

On the robot server, install the COLA package into the local mjlab environment
without changing mjlab's pinned dependency set:

```bash
cd /home/sbing/git_prj/mj_lab
/home/sbing/.local/bin/uv pip install --python .venv/bin/python 'setuptools<81'
/home/sbing/.local/bin/uv pip install --python .venv/bin/python --no-deps -e /home/sbing/git_prj/COLA
/home/sbing/.local/bin/uv run --no-sync list-envs | grep Mjlab-COLA-FixedBar-Unitree-G1
```

The mjlab environment already includes MuJoCo Warp, Viser, TensorBoard, and
RSL-RL. The setuptools constraint retains `pkg_resources`, which this
TensorBoard version imports. COLA selects TensorBoard as its training logger.

## Train

Start with 256 environments on one available GPU, then increase the batch size
after checking memory use:

```bash
cd /home/sbing/git_prj/mj_lab
CUDA_VISIBLE_DEVICES=0 /home/sbing/.local/bin/uv run --no-sync train Mjlab-COLA-FixedBar-Unitree-G1 \
  --env.scene.num-envs 256 \
  --agent.max-iterations 5000 \
  --agent.run-name cola-fixed-bar
```

The run writes TensorBoard event files below
`logs/rsl_rl/cola_g1_fixed_bar/`. View them with:

```bash
cd /home/sbing/git_prj/mj_lab
/home/sbing/.local/bin/uv run --no-sync tensorboard --logdir logs/rsl_rl/cola_g1_fixed_bar \
  --host 0.0.0.0 --port 16006
```

## Browser Viser

After training, launch the policy in the browser-based Viser viewer:

```bash
cd /home/sbing/git_prj/mj_lab
CUDA_VISIBLE_DEVICES=0 /home/sbing/.local/bin/uv run --no-sync play Mjlab-COLA-FixedBar-Unitree-G1 \
  --viewer viser \
  --env.scene.num-envs 1
```

Forward ports 8080 and 16006 over SSH when viewing remotely. The `play` command
serves Viser, while the training command writes TensorBoard event files.

## Smoke test

The task can be tested with a short training run before a longer experiment:

```bash
cd /home/sbing/git_prj/mj_lab
CUDA_VISIBLE_DEVICES=0 /home/sbing/.local/bin/uv run --no-sync train Mjlab-COLA-FixedBar-Unitree-G1 \
  --env.scene.num-envs 32 \
  --agent.max-iterations 2 \
  --agent.run-name cola-smoke
```
