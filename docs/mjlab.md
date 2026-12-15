# COLA on mjlab

## Training on zjutrobot706

The server checkout is installed editable in the sibling mj_lab environment
(Python 3.13, mjlab 1353189, rsl-rl-lib 5.5.1). Use Python's -P flag to avoid
shadowing installed RSL-RL with the Isaac Lab submodule in the checkout.
Only a fresh environment needs the following installation steps.

```bash
cd /home/sbing/git_prj/mj_lab
/home/sbing/.local/bin/uv pip install --python .venv/bin/python 'setuptools<81'
/home/sbing/.local/bin/uv pip install --python .venv/bin/python --no-deps -e ../COLA
```

Run the following in the server shell. Choose an available GPU. The log
directory must be new. Omit --log-dir to use a fresh UTC timestamp.

```bash
cd /home/sbing/git_prj/COLA
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
../mj_lab/.venv/bin/python -P -m cola_mjlab.train --phase all --num-envs 256 --iterations 10000 8000 16000 --tb-port 16006 --log-dir logs/cola_full
```

Each phase starts from the final checkpoint of its predecessor. To train
separately, use these commands with the same environment variables.

```bash
../mj_lab/.venv/bin/python -P -m cola_mjlab.train --phase 1 --log-dir logs/base --tb-port 16006
../mj_lab/.venv/bin/python -P -m cola_mjlab.train --phase 2 --checkpoint logs/base/phase1/model_9999.pt --log-dir logs/teacher --tb-port 16006
../mj_lab/.venv/bin/python -P -m cola_mjlab.train --phase 3 --checkpoint logs/teacher/phase2/model_7999.pt --log-dir logs/student --tb-port 16006
```

Specify the same phase as a checkpoint to restore model and optimizer for
additional iterations in a fresh run. Simulation episodes start over.
With --phase all and a checkpoint, training begins at the next phase.
Checkpoints are saved every 500 iterations and at phase end. Only checkpoints
from this entry point are supported. The older train_mjlab.sh and
Mjlab-COLA-FixedBar-Unitree-G1 run the independent PPO baseline.

## Terminal output

Each phase prints an aligned summary every iteration. Use `--log-interval 10`
for the first, every tenth and final iteration. Add `--log-full` for Phase 1
reward components. TensorBoard still receives all available metrics every
iteration. The displayed iteration counts completed updates (checkpoint index
plus one). Steps, elapsed time and ETA cover the current phase of this run.

## Check Phase 1 before training the teacher

Use a fresh log directory for each run. For a single stage, --iterations
accepts one number. This example continues an existing Phase 1 run.

```bash
../mj_lab/.venv/bin/python -P -m cola_mjlab.train --phase 1 --num-envs 4096 --iterations 1000 --save-every 100 --checkpoint logs/cola_full/phase1/model_9999.pt --log-dir logs/phase1_recovery --tb-port 16006
../mj_lab/.venv/bin/python -P -m cola_mjlab.eval_phase1 logs/cola_full/phase1/model_9999.pt logs/phase1_recovery/phase1/model_10999.pt
```

The evaluation uses mean actions without pushes or observation noise, 64 trials
per command and 0.78 m requested height. After one second of warmup it measures
five seconds of world displacement, velocity and yaw rate. Check survival alongside
the means, which exclude any episode that reset. At 1 m/s expect 5 m forward.
Check both lateral directions, reverse, turning and drift at rest before freezing.

TensorBoard Motion/target_mps, projected_mps and error_mps use commands
above 0.1 m/s. Projection is signed along the requested direction. Track
lateral_projected_mps separately. Reward/ records weighted locomotion terms
before time scaling. Return values across reward versions are incomparable.

Phase 1 follows the main locomotion terms of a24ab5b Phase1RewardCfg.
The mjlab version adds 4 times the reduction in planar speed-vector error
relative to standing (floor -0.5 m/s before weighting), and assigns 25% of
nonstanding samples to lateral travel. It uses flat terrain, mjlab termination
and contact sensing, wrist-derived palm poses and a subset of the original
joint penalties. Isaac Lab terrain, randomization and contact dynamics differ.

## Populations and distributed training

Phase 1 uses 10 frames of velocity, height, palm targets and proprioception
(1110 actor and 1160 critic inputs). Phase 2 freezes the base networks and
action noise, adds zero-initialized residual outputs and uses the bar state,
true mass and controller commands (1310 actor and 1360 critic inputs).
Phase 3 collects student rollouts and regresses to the frozen teacher, routing
empty scenes to the base actor. Each of 25 student frames contains 112 values
including mass with an episode-fixed uniform bias of ±0.5 kg. Empty scenes
use a latent mass from the same 0.8 to 4 kg distribution.

Eight processes assign ranks 0–2 to left weld, 3–5 to right weld and 6–7 to
no object. Otherwise each GPU simulates three independent scenes with a 3:3:2
split, requiring a multiple of eight environments per GPU. The second wrist
has a point constraint. The original bar controller runs at 400 Hz.
Use torchrun for multiple GPUs, for example on two available cards.

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONSAFEPATH=1 ../mj_lab/.venv/bin/torchrun --standalone --nproc_per_node=2 -m cola_mjlab.train --phase all --num-envs 256 --tb-port 16006
```

## Viewing and testing

From the local machine, forward ports with
`ssh -N -L 16006:127.0.0.1:16006 -L 18080:127.0.0.1:18080 zjutrobot706`.
Open http://127.0.0.1:16006 during training. TensorBoard exits with training.
For saved runs, start it manually with
`../mj_lab/.venv/bin/tensorboard --host 127.0.0.1 --port 16006 --logdir logs/cola_full`.
Replay a saved policy in a separate server terminal at http://127.0.0.1:18080
with --side left, right or none.

```bash
cd /home/sbing/git_prj/COLA
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ../mj_lab/.venv/bin/python -P -m cola_mjlab.train --phase play --checkpoint logs/cola_full/phase3/model_15999.pt --side left --viser-port 18080
```

For a short test from the checkout, use a fresh output directory.

```bash
../mj_lab/.venv/bin/python -P -m cola_mjlab.train --num-envs 32 --iterations 3 3 3 --log-dir logs/cola_check
../mj_lab/.venv/bin/python -P tests/check_mjlab_run.py logs/cola_check
```

## Scope

This ports the training stages to mjlab's G1, PPO, flat terrain and contact
model. The tracking rewards, hand trajectories, command sampling, domain
randomization, action delay and termination criteria differ from Isaac Lab.
Bar contacts are disabled and the wrists are constrained. The exported
student.jit uses mjlab joint order and defaults. It requires separate adaptation
and validation for the original deployment pipeline. Short tests check data
flow and optimization only. Paper performance and transfer remain unverified.
