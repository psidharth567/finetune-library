# Running the library

## Docker image

Published at `ghcr.io/psidharth567/finetune-library` (tags: `latest`, and the
package version, e.g. `1.0.0`). Configs, launch scripts, and tests are baked
into the image at `/opt/toolkit/finetune-library`.

### Building it yourself

Build context is the repo root. The image installs five prebuilt kernel
wheels from `wheels/` (gitignored): `flash_attn`, `flash_attn_3`, `deep_ep`,
`causal_conv1d`, `mamba_ssm` (cp312 / torch 2.11 / CUDA 12). Download the
exact set from the
[`wheels-torch2.11-cu129`](https://github.com/psidharth567/finetune-library/releases/tag/wheels-torch2.11-cu129)
release (sha256-verified):

```bash
scripts/fetch_wheels.sh
```

`docker/build_deepep_wheel.sh` rebuilds `deep_ep` from source. A missing
wheel fails the build loudly by default; pass `ALLOW_MISSING_WHEELS=1` to
intentionally build a reduced image (e.g. SDPA-only attention, no DeepEP).

`unsloth` is **not** installed by default — `unsloth==2026.7.6` crashes at
import under torch 2.11 ("Artifact of type=inductor already registered").
Opt in with `--build-arg INSTALL_UNSLOTH=1` if you specifically need it; every
production config in this repo uses `backend: native` and does not require it.

Build (runs the full CPU pytest suite as part of the build):

```bash
scripts/build.sh latest                  # -> ghcr.io/psidharth567/finetune-library:latest
NODE=<host> scripts/build.sh mytag       # build on a remote host via ssh
```

### Running

Run:

```bash
scripts/run.sh configs/models/qwen3-8b-cpt.yaml train
scripts/run.sh configs/models/qwen3-8b-cpt.yaml benchmark
NODE=<host> GPUS=0,1,2,3 scripts/run.sh configs/models/qwen3-8b-cpt.yaml train
DEV=1 scripts/run.sh configs/models/qwen3-8b-cpt.yaml train   # live source, bind-mounted
scripts/run.sh _ merge --checkpoint outputs/qwen3-8b-cpt/final --output outputs/qwen3-8b-cpt/merged
```

`scripts/run.sh` env vars:

| Var | Default | Purpose |
|---|---|---|
| `NODE` | unset (run locally) | ssh to this host and run there |
| `IMAGE` | `ghcr.io/psidharth567/finetune-library:latest` | image to run (pulled if missing) |
| `HF_HOME` | `<repo>/.cache/huggingface` | HF cache mounted at `/cache` inside the container |
| `SHARED_DIR` | unset | host dir mounted at the same path, so absolute paths in configs resolve |
| `DATA_DIR` | unset | extra host dir bind-mounted at `/data` |
| `EXTRA_MOUNTS` | unset | extra `-v host:container[:ro]` args, space separated |
| `DEV` | `0` | `1` = bind-mount live source over `/opt/toolkit/finetune-library` |
| `GPUS` | unset (all GPUs) | comma list, e.g. `0,1,2,3` |
| `HF_HUB_OFFLINE` | `1` (inside container) | `1` fails loudly instead of silently downloading a missing revision; `0` allows downloads |
| `LOG` | `<repo>/logs/run-<timestamp>.log` | log file path |
| `RUN_AS_ROOT` | `0` | `1` skips `--user`, runs as root inside the container |
| `HF_TOKEN` | unset | forwarded if set (gated models); local runs only, not over `NODE=` |

`scripts/run.sh` mounts the repo's `HF_HOME` at `/cache`, the repo's `outputs/`
and `.cache/` over the baked tree (so repo-relative `output_dir` and prepared
data land on the host). Set `SHARED_DIR` to mount a shared filesystem at the
same path. It runs as your
invoking uid:gid by default (so outputs aren't root-owned), forwards NCCL env
vars and every `FINETUNE_*` env var that's set on the host, and uses
`--gpus all --ipc=host --ulimit memlock=-1 --shm-size=64g` (or `GPUS=...` for
a subset).

## Commands

| Command | Purpose |
|---|---|
| `finetune-lib init` | Scaffold project config and directories |
| `finetune-lib prepare-data` | Tokenize and pack dataset |
| `finetune-lib train` | Run training (CPT, SFT, or DPO) |
| `finetune-lib benchmark` | Measure throughput (warmup + measured steps) |
| `finetune-lib merge` | Merge adapter into base weights |

`train`/`benchmark` run distributed via `torchrun` — use
`scripts/production/launch-one-node.sh <config.yaml> [train|benchmark]`
(`NPROC_PER_NODE`, default 8) rather than invoking `finetune-lib` directly.
`merge` takes `--checkpoint`/`--output`/`--device`/`--max-shard-size`/
`--validation-text` instead of `--config`.

## Model weights and caching

`model.cache_dir` in a config defaults to `None`, which means the standard
Hugging Face hub cache (`$HF_HOME/hub`). `scripts/run.sh` mounts the host `HF_HOME` (default
`<repo>/.cache/huggingface`) at `/cache` inside the container. Registry models
are resolved at their pinned revision; hub network calls are disallowed by
default inside the container (`HF_HUB_OFFLINE=1`) so a missing revision fails
loudly instead of silently downloading. Set `HF_HUB_OFFLINE=0` to allow
downloads. An optional `FINETUNE_WEIGHTS_DIR` env var can point at a flat directory
of `<ModelName>/` weight folders instead — only used if you set it.

## SLURM

```bash
export CONFIG_PATH=/path/to/config.yaml
export HF_HOME=/path/to/.cache/huggingface
sbatch scripts/slurm/train-one-node.sh
```

## Important runtime rules

- Set `HF_HOME` under a project/data volume, not `~/` (home directories are
  often small or ephemeral). Default: `<repo>/.cache/huggingface`.
- `model.cache_dir`, if set explicitly, is passed straight through as the
  `huggingface_hub`/`transformers` `cache_dir=` kwarg — snapshots land at
  `<cache_dir>/models--org--name` directly, **not**
  `<cache_dir>/hub/models--org--name`. Leave it `None` (the default) to use
  the standard `$HF_HOME/hub` cache layout instead.
- Do **not** use `torch_compile` with Liger kernels (auto-skipped).
- For MoE + `grouped_mm`, block-level compile is auto-downgraded to `loss_only`.
- Qwen 3.5: export `FLA_SKIP_TRITON_AUTOTUNE=1` on memory-tight EP runs.

## Publish (maintainers)

```bash
PUSH_GHCR=1 scripts/build.sh 1.0.0
PUSH_GHCR=1 scripts/build.sh latest
```

Requires `docker login ghcr.io` with a GitHub PAT (`write:packages`).
`IMAGE_NAME` overrides the registry path for a fork.
