# Benchmarks and correctness checks

Measured on one node with 8x H100 80 GB, using the versions in `uv.lock`. Throughput is the median
number of non-padding tokens per second for the whole node, at sequence length 2,048 with LoRA rank 32.

## Throughput

| Model | Layout | tok/s | Peak GiB per GPU |
|---|---|---:|---:|
| DeepSeek-R1-Distill-Llama-8B | DDP | 112k | 52 |
| OLMo-2-7B | DDP | 102k | 57 |
| Qwen3-8B | DDP | 97.9k | 58 |
| OLMo-3-7B | DDP | 97.1k | 57 |
| Qwen3-14B | DDP | 58.2k | 60 |
| OLMo-2-13B | DDP | 57.2k | 60 |
| Gemma4-26B-A4B | DDP | 34.7k | 75 |
| Qwen3.5-35B-A3B | FSDP + expert parallel | 18.0k | 75 |
| OLMo-3-32B | DDP | 18.0k | 64 |
| Qwen3-32B | DDP | 17.7k | 65 |
| Gemma4-31B | DDP | 11.5k | 64 |

These use the configs in `configs/models/`, which differ in batch size. If a model doesn't fit with
DDP, use FSDP or HSDP. Qwen3-32B then needs 23 to 29 GiB per GPU instead of 65, at 13.8k tok/s.

Full fine-tuning of OLMo-2-13B (`lora: null`, sequence length 4,096) ran at 18.5k tok/s on one node and
32k tok/s on two, with a 35 GiB peak.

DPO on Qwen3-8B (sequence length 4,096) ran at 38k tok/s with a 24.7 GiB peak.

## Correctness checks

| Check | Result |
|---|---|
| DDP, FSDP and HSDP after 20 steps, Qwen3-8B | final loss 1.3598 / 1.3594 / 1.3594 |
| Expert parallel forward pass, native all-to-all | identical to the unsharded model |
| Packed SFT when the other examples in the window change | an example's loss doesn't change |
| New DPO adapter | loss is exactly ln 2 |
| Resume from a checkpoint | next step's loss is identical to an uninterrupted run |
| Merge an adapter into the base | logits within the 2% error gate |

Benchmark your own config with `scripts/run.sh <config> benchmark`. It writes `benchmark.json` to the
output directory. Compare kernels or layouts over at least 30 minutes, since some slow down over time.
