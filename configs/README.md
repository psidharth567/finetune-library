# Configs

| Folder | Use |
|---|---|
| `models/` | One tuned production config per supported model. **Start here.** |
| `examples/` | Small SFT and DPO runs on the checked-in data. |
| `benchmarks/` | Every configuration measured while choosing the defaults, kept for reference. |

Benchmark files are named `<model>-<backend and options>.yaml`:

| Part | Meaning |
|---|---|
| `native`, `liger`, `unsloth` | model kernels |
| `ddp`, `hsdp2`, `hsdp4`, `fsdp` | parallelism, with the shard group size |
| `ep4`, `ep8` | expert-parallel group size |
| `sdpa`, `flash`, `flash2`, `fa3` | attention kernel |
| `fused` | chunked LoRA-aware LM-head loss |
| `grouped` | grouped expert matrix multiplies |
| `batchN` | sequences per GPU |
| `no-checkpoint`, `nc` | no activation checkpointing |
| `smoke`, `parity` | short correctness run, not a measurement |

[docs/benchmarks.md](../docs/benchmarks.md) has the results for the production configs.
