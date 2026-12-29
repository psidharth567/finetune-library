#!/usr/bin/env bash
# Run a finetune-library command in the standalone Docker image.
#
# Usage:
#   scripts/run.sh CONFIG [train|benchmark|prepare-data|merge ...]
#
# Env:
#   NODE              Optional. ssh to this host and run there. Unset = run
#                      on the current host. The repo path must be the same on
#                      that host (shared filesystem).
#   IMAGE             Docker image (default: ghcr.io/psidharth567/finetune-library:latest;
#                      pulled automatically if not present locally)
#   HF_HOME           HF cache root on the host (default: <repo>/.cache/huggingface)
#   SHARED_DIR        Host dir to mount at the same path, e.g. a shared filesystem (optional)
#   DATA_DIR          Extra host dir to bind-mount at /data (optional)
#   EXTRA_MOUNTS      Extra `-v host:container[:ro]` args, space separated (optional)
#   DEV               1 = bind-mount the live finetune-library source tree over
#                      /opt/toolkit/finetune-library inside the image (default: 0)
#   GPUS              Comma list, e.g. "0,1,2,3" (default: all GPUs)
#   HF_HUB_OFFLINE    1 = forbid HF hub network calls, fail loudly instead of
#                      silently downloading if a pinned revision is missing
#                      from cache (default: 1). Set 0 to allow downloads.
#   LOG               Log file path (default: <repo>/logs/run-<ts>.log)
#   RUN_AS_ROOT       1 = skip --user (default: 0, runs as invoking uid:gid)
#   HF_TOKEN          Forwarded if set (gated models; local runs only, not over NODE=)
#   NNODES            >1 = multi-node train/benchmark: run this script once per node (same NNODES,
#                      MASTER_ADDR, MASTER_PORT; NODE_RANK 0..NNODES-1). Adds host networking and the
#                      InfiniBand devices to the container (scripts/production/launch-multi-node.sh).
#   NODE_RANK, MASTER_ADDR, MASTER_PORT (default 29500)   multi-node rendezvous (NNODES > 1)
set -euo pipefail

FINETUNE_LIBRARY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG="${1:?usage: run.sh CONFIG [train|benchmark|prepare-data|merge ...]}"
shift || true
SUBCOMMAND="${1:-train}"
shift || true
EXTRA_ARGS=("$@")

NODE="${NODE:-}"
IMAGE="${IMAGE:-ghcr.io/psidharth567/finetune-library:latest}"
HF_HOME="${HF_HOME:-${FINETUNE_LIBRARY_ROOT}/.cache/huggingface}"
DATA_DIR="${DATA_DIR:-}"
EXTRA_MOUNTS="${EXTRA_MOUNTS:-}"
DEV="${DEV:-0}"
GPUS="${GPUS:-}"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="${LOG:-${FINETUNE_LIBRARY_ROOT}/logs/run-${TS}.log}"
RUN_AS_ROOT="${RUN_AS_ROOT:-0}"

mkdir -p "$(dirname "${LOG}")" "${HF_HOME}"

# Writable per-invoker cache dirs for triton/inductor/uv/etc when running as
# non-root: containers have no home dir for an arbitrary host uid, so point
# every cache env var at a host-mounted, already-writable location.
RUNTIME_HOME="${FINETUNE_LIBRARY_ROOT}/.cache/container-home"
mkdir -p "${RUNTIME_HOME}/triton" "${RUNTIME_HOME}/inductor" "${RUNTIME_HOME}/uv" "${FINETUNE_LIBRARY_ROOT}/outputs"

INVOKER_UID="$(id -u)"
INVOKER_GID="$(id -g)"
# `--user uid:gid` below runs as an arbitrary uid the container's /etc/passwd
# has no entry for. That's normally harmless, but torch._inductor.codecache
# computes a module-level `_HEADER_DIR` constant at import time via
# default_cache_dir(), which unconditionally calls Python's
# getpass.getuser() -- and that function falls back to pwd.getpwuid(uid)
# only when none of LOGNAME/USER/LNAME/USERNAME are already set, raising
# `KeyError: getpwuid(): uid not found` otherwise. This crashes any run that
# imports torch dynamo/inductor internals (observed on Qwen3.5 EP+FSDP+FA3),
# even though TORCHINDUCTOR_CACHE_DIR is already set below -- that env var
# is honored by the *runtime* cache path, not by this particular
# import-time constant. Setting USER/LOGNAME makes getpass.getuser() return
# immediately from the environment, so it never reaches pwd.getpwuid at all.
INVOKER_USER="$(id -un)"

GPU_ARGS=(--gpus all)
if [[ -n "${GPUS}" ]]; then
  GPU_ARGS=(--gpus "device=${GPUS}")
fi

MOUNT_ARGS=(
  -v "${HF_HOME}:/cache"
  -v "${RUNTIME_HOME}:/runtime_home"
)
# Shared-filesystem convenience: mount SHARED_DIR at the same path so absolute
# data/output paths in configs resolve unchanged.
if [[ -n "${SHARED_DIR:-}" ]]; then
  MOUNT_ARGS+=(-v "${SHARED_DIR}:${SHARED_DIR}")
fi
if [[ -n "${DATA_DIR}" ]]; then
  MOUNT_ARGS+=(-v "${DATA_DIR}:/data")
fi
if [[ "${DEV}" == "1" ]]; then
  MOUNT_ARGS+=(-v "${FINETUNE_LIBRARY_ROOT}:/opt/toolkit/finetune-library")
else
  # Configs use repo-relative outputs/ and .cache/ (prepared data). The baked
  # tree is read-only for a non-root --user and discarded by --rm, so back
  # both with the host repo's dirs: writable, and results survive the run.
  MOUNT_ARGS+=(
    -v "${FINETUNE_LIBRARY_ROOT}/outputs:/opt/toolkit/finetune-library/outputs"
    -v "${FINETUNE_LIBRARY_ROOT}/.cache:/opt/toolkit/finetune-library/.cache"
    -v "${FINETUNE_LIBRARY_ROOT}/data:/opt/toolkit/finetune-library/data:ro"
  )
fi
# The image has the configs of its own version baked in. Mount the caller's file,
# so edited and new configs are used without rebuilding.
CONFIG_ARG="${CONFIG}"
if [[ -f "${CONFIG}" ]]; then
  CONFIG_ABS="$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")"
  CONFIG_ARG="/run-config/$(basename "${CONFIG}")"
  MOUNT_ARGS+=(-v "${CONFIG_ABS}:${CONFIG_ARG}:ro")
elif [[ "${SUBCOMMAND}" != "merge" ]]; then
  echo "error: config not found: ${CONFIG}" >&2
  exit 2
fi
if [[ -n "${EXTRA_MOUNTS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_MOUNTS})
  for m in "${EXTRA_ARR[@]}"; do
    MOUNT_ARGS+=(-v "${m}")
  done
fi

USER_ARGS=()
if [[ "${RUN_AS_ROOT}" != "1" ]]; then
  USER_ARGS=(--user "${INVOKER_UID}:${INVOKER_GID}")
fi

# NCCL / distributed env pass-through (only forwarded if actually set on host).
NCCL_ENV_ARGS=()
for var in NCCL_SOCKET_IFNAME NCCL_IB_DISABLE NCCL_IB_HCA NCCL_NVLS_ENABLE \
           NCCL_DEBUG NCCL_P2P_DISABLE NCCL_NET_GDR_LEVEL NCCL_CROSS_NIC \
           MASTER_ADDR MASTER_PORT WORLD_SIZE RANK LOCAL_RANK; do
  if [[ -n "${!var:-}" ]]; then
    NCCL_ENV_ARGS+=(-e "${var}=${!var}")
  fi
done
# Forward every FINETUNE_* debug/feature flag (e.g. FINETUNE_DEBUG_EXPERT_IDS).
while IFS='=' read -r var _; do
  NCCL_ENV_ARGS+=(-e "${var}=${!var}")
done < <(env | grep -E '^FINETUNE_[A-Z0-9_]+=' || true)
# HF_TOKEN (gated models) is forwarded by name only, so its value never lands
# in the generated command file. Local runs only: it is not carried over ssh.
if [[ -n "${HF_TOKEN:-}" ]]; then
  NCCL_ENV_ARGS+=(-e HF_TOKEN)
fi

# Number of processes for torchrun (train/benchmark): derived from GPUS if set,
# else NPROC_PER_NODE, else 8 (matches scripts/production/launch-one-node.sh).
if [[ -n "${GPUS}" ]]; then
  NPROC_PER_NODE="${NPROC_PER_NODE:-$(( $(tr ',' '\n' <<<"${GPUS}" | wc -l) ))}"
else
  NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
fi

# Shell-quote each argument: INNER_SCRIPT is re-parsed by bash inside the
# container, so a plain "${EXTRA_ARGS[*]}" join splits multi-word arguments
# (e.g. `merge --validation-text "The capital of France is"`).
EXTRA_ARGS_STR=""
for arg in "${EXTRA_ARGS[@]}"; do
  EXTRA_ARGS_STR+=" $(printf '%q' "${arg}")"
done
CONFIG_ARG_Q="$(printf '%q' "${CONFIG_ARG}")"

# train/benchmark run distributed via torchrun (scripts/production/launch-one-node.sh);
# prepare-data/init are single-process finetune-lib invocations that take
# --config. merge is also single-process but its CLI (cli.py's "merge"
# subparser) takes --checkpoint/--output/--device/--max-shard-size/
# --validation-text instead and has no --config option at all, so it cannot
# go through the generic --config passthrough below -- doing so used to fail
# every merge invocation with "unrecognized arguments: --config". The
# required CONFIG positional is kept only for a uniform call signature
# (`run.sh <placeholder> merge --checkpoint ... --output ...`); its value is
# ignored for merge.
NNODES="${NNODES:-1}"
MULTINODE_ARGS=""
if [[ "${NNODES}" -gt 1 ]]; then
  : "${NODE_RANK:?NNODES > 1 requires NODE_RANK}" "${MASTER_ADDR:?NNODES > 1 requires MASTER_ADDR}"
  # NCCL between nodes needs the host network and the RDMA devices.
  MULTINODE_ARGS="--network=host --cap-add=IPC_LOCK"
  [[ -d /dev/infiniband ]] && MULTINODE_ARGS+=" --device=/dev/infiniband"
fi

case "${SUBCOMMAND}" in
  train|benchmark)
    if [[ "${NNODES}" -gt 1 ]]; then
      INNER_CMD="NNODES=${NNODES} NODE_RANK=${NODE_RANK} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT:-29500} NPROC_PER_NODE=${NPROC_PER_NODE} scripts/production/launch-multi-node.sh ${CONFIG_ARG_Q} ${SUBCOMMAND}"
    else
      INNER_CMD="NPROC_PER_NODE=${NPROC_PER_NODE} scripts/production/launch-one-node.sh ${CONFIG_ARG_Q} ${SUBCOMMAND}"
    fi
    ;;
  merge)
    INNER_CMD="finetune-lib merge${EXTRA_ARGS_STR}"
    ;;
  *)
    INNER_CMD="finetune-lib ${SUBCOMMAND} --config ${CONFIG_ARG_Q}${EXTRA_ARGS_STR}"
    ;;
esac

# Built as a single physical line per statement (no backslash-newline
# continuations): those get consumed unpredictably once this text is re-read
# from a heredoc/temp file, silently mangling the docker invocation.
DOCKER_ARGS_LINE="--rm ${GPU_ARGS[*]} ${MULTINODE_ARGS} --ipc=host --ulimit memlock=-1 --shm-size=64g ${USER_ARGS[*]} ${MOUNT_ARGS[*]} -e HOME=/runtime_home -e USER=${INVOKER_USER} -e LOGNAME=${INVOKER_USER} -e TRITON_CACHE_DIR=/runtime_home/triton -e TORCHINDUCTOR_CACHE_DIR=/runtime_home/inductor -e UV_CACHE_DIR=/runtime_home/uv -e XDG_CACHE_HOME=/runtime_home -e HF_HOME=/cache -e HUGGINGFACE_HUB_CACHE=/cache/hub -e HF_HUB_OFFLINE=\"\${HF_HUB_OFFLINE:-1}\" -e FLA_SKIP_TRITON_AUTOTUNE=\"\${FLA_SKIP_TRITON_AUTOTUNE:-1}\" ${NCCL_ENV_ARGS[*]}"

INNER_SCRIPT="set -euo pipefail; cd \"\${FINETUNE_LIBRARY_ROOT:-/opt/toolkit/finetune-library}\"; if [[ -f pyproject.toml ]]; then uv pip install -e . --no-deps -q 2>/dev/null || true; fi; ${INNER_CMD}"

# INNER_SCRIPT goes inside single quotes below; escape any single quote the
# %q-quoted arguments carry.
INNER_SCRIPT_SQ="${INNER_SCRIPT//\'/\'\\\'\'}"

run_cmd=$(cat <<CMD
set -euo pipefail
mkdir -p "${HF_HOME}" "${RUNTIME_HOME}/triton" "${RUNTIME_HOME}/inductor" "${RUNTIME_HOME}/uv" "${FINETUNE_LIBRARY_ROOT}/outputs"
# The image prefers CUDA compatibility libraries, for datacenter drivers older than 570. Newer
# drivers don't need them and fail with them, and GeForce cards don't support them.
driver="\$(sed -n 's/^NVRM.* \([0-9][0-9][0-9]\)\.[0-9].*/\1/p' "${NVIDIA_VERSION_FILE:-/proc/driver/nvidia/version}" 2>/dev/null | head -1)"
driver_args=()
if [[ "\${driver:-0}" -ge 570 ]]; then driver_args=(-e LD_LIBRARY_PATH=/usr/local/cuda/lib64); fi
docker run "\${driver_args[@]}" ${DOCKER_ARGS_LINE} "${IMAGE}" bash -lc '${INNER_SCRIPT_SQ}' 2>&1 | tee "${LOG}"
CMD
)

echo "[run] image=${IMAGE} node=${NODE:-<local:$(hostname)>} config=${CONFIG} subcommand=${SUBCOMMAND}"
echo "[run] HF_HOME(host)=${HF_HOME}  log=${LOG}"

# Write the generated command to a file and pipe that file's bytes verbatim
# (avoids double heredoc/quote-escaping issues from nesting a script-with-quotes
# inside another heredoc).
RUN_SCRIPT="$(mktemp)"
trap 'rm -f "${RUN_SCRIPT}"' EXIT
printf '%s\n' "${run_cmd}" > "${RUN_SCRIPT}"

if [[ -n "${NODE}" ]]; then
  ssh -o BatchMode=yes -o StrictHostKeyChecking=no "${NODE}" bash -s < "${RUN_SCRIPT}"
else
  bash "${RUN_SCRIPT}"
fi

echo "[run] done. Log: ${LOG}"
