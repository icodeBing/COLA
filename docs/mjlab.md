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

From a local terminal with SSH access to the training server, run

```bash
(
  port=16006
  ssh -t -L "127.0.0.1:$port:127.0.0.1:$port" zjutrobot706 \
    "tmux new-session -A -s cola-$port env CUDA_VISIBLE_DEVICES=1 TB_PORT=$port /home/sbing/git_prj/COLA/train_mjlab.sh"
)
```

Open http://127.0.0.1:16006 locally. Choose a port free on both machines.
The tmux session survives disconnects. Run the same command to reconnect
while training is active. Once the session ends, running it starts a new job.
TensorBoard stops when training exits. Logs and checkpoints remain under
`/home/sbing/git_prj/mj_lab/logs/rsl_rl/cola_g1_fixed_bar/`.

The launcher defaults to 256 environments and 5000 PPO iterations. To run
directly on the server with your own SSH forwarding, use

```bash
cd /home/sbing/git_prj/COLA
CUDA_VISIBLE_DEVICES=1 TB_PORT=16006 NUM_ENVS=256 MAX_ITERATIONS=5000 ./train_mjlab.sh
```

## Browser Viser

After training, launch the policy in the browser-based Viser viewer:

```bash
cd /home/sbing/git_prj/mj_lab
CUDA_VISIBLE_DEVICES=0 /home/sbing/.local/bin/uv run --no-sync play Mjlab-COLA-FixedBar-Unitree-G1 \
  --viewer viser \
  --num-envs 1 --checkpoint-file /path/to/model_4999.pt
```

Replace the checkpoint path with a saved model and forward port 8080 over SSH. The `play` command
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
