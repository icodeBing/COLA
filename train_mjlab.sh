#!/usr/bin/env bash
# Run from the COLA checkout installed in the sibling mj_lab environment.
set -euo pipefail
cd "${MJLAB_DIR:-$(dirname "$(realpath "$0")")/../mj_lab}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
port=${TB_PORT:-16006}
logdir=logs/rsl_rl/cola_g1_fixed_bar
mkdir -p "$logdir"

# Avoid mistaking another TensorBoard instance for the one launched below.
.venv/bin/python - "$port" <<'PY'
import socket
import sys

port = sys.argv[1]
if not port.isdecimal() or not 1 <= int(port) <= 65535:
    sys.exit("TB_PORT must be between 1 and 65535")
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", int(port)))
    except OSError as exc:
        sys.exit(f"Cannot bind TB_PORT={port}: {exc}. Choose another TB_PORT.")
PY

.venv/bin/tensorboard --logdir "$logdir" --host 127.0.0.1 --port "$port" --reload_interval 2 &
tb_pid=$!
stop_tensorboard() {
    kill "$tb_pid" 2>/dev/null || true
    wait "$tb_pid" 2>/dev/null || true
}
trap stop_tensorboard EXIT
url="http://127.0.0.1:$port"
deadline=$((SECONDS + 30))
until curl --noproxy '*' -fs --max-time 2 "$url/data/logdir" >/dev/null; do
    if ! kill -0 "$tb_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "TensorBoard failed to start at $url" >&2
        exit 1
    fi
    sleep 0.5
done
echo "TensorBoard ready at $url"

.venv/bin/train Mjlab-COLA-FixedBar-Unitree-G1 \
    --env.scene.num-envs "${NUM_ENVS:-256}" \
    --agent.max-iterations "${MAX_ITERATIONS:-5000}" \
    --agent.run-name "${RUN_NAME:-cola-fixed-bar}"
