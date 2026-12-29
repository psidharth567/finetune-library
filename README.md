# finetune-library

Fine-tune language models from 7B to 35B on one or more multi-GPU nodes, from a single YAML file.

- **Three tasks:** continued pretraining, supervised fine-tuning (SFT) and DPO.
- **LoRA or full weights**, for dense and mixture-of-experts models.
- **Tuned configs for 12 models**, with pinned revisions. Qwen3-8B trains at 98k tokens/s on 8x H100.
- **A prebuilt Docker image** with all the compiled kernels, so there is nothing to build.
- **Standard outputs:** a PEFT adapter or a Hugging Face checkpoint that vLLM can serve.

## Requirements

| To do this | You need |
|---|---|
| Train | Linux, Docker with the NVIDIA Container Toolkit, H100 or H200 GPUs |
| Run the demo and tests | Python 3.12, no GPU |

The configs are tuned for 8 GPUs with 80 GB, and also work on one: put `GPUS=0` in front of any
`scripts/run.sh` command. The memory needed per GPU stays the same, so on one GPU use LoRA with a 7B to
14B model. Qwen3.5-35B-A3B needs at least 4 GPUs.

## Quick start

```bash
git clone https://github.com/psidharth567/finetune-library && cd finetune-library

# First run downloads the image and Qwen3-8B, then trains 4 DPO steps on the sample data
HF_HUB_OFFLINE=0 scripts/run.sh configs/examples/qwen3-8b-dpo.yaml train
```

Later runs work offline. Use `GPUS=0,1` to pick GPUs, and `HF_TOKEN` for gated models.

The run writes to `outputs/qwen3-8b-dpo/`:

| Path | Contents |
|---|---|
| `final/` | the trained adapter |
| `metrics.jsonl`, `train.log` | metrics for every step, and the log |
| `resolved_config.json` | the exact config used |

Merge the adapter into the base model:

```bash
scripts/run.sh _ merge --checkpoint outputs/qwen3-8b-dpo/final --output outputs/qwen3-8b-dpo/merged
```

## Use your own data

Write one JSON object per line and set `data.path` and `data.format`:

| Task | `data.format` | Row |
|---|---|---|
| `sft` | `messages` | `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` |
| `sft` | `prompt_completion` | `{"prompt": "...", "completion": "..."}` |
| `dpo` | `preference` | `{"prompt": "...", "chosen": "...", "rejected": "..."}` |
| `cpt` | `text` | `{"text": "..."}` |

```yaml
# my-run.yaml
version: 1
task: sft
model: {name: qwen3-8b}
data: {path: data/my_data.jsonl, format: messages, packing: true}
lora: {rank: 32, alpha: 64}       # or `lora: null` to train all weights
training: {output_dir: outputs/my-run, max_seq_length: 2048, max_steps: 500}
```

```bash
scripts/run.sh my-run.yaml train
```

Keep configs and data inside the repository folder, or mount another folder with `SHARED_DIR=/path`.
Unknown fields are errors. In SFT and DPO, examples that are too long are dropped and counted, never
cut. For the best speed, start from the config for your model in [`configs/models/`](configs).

## Try it without a GPU

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -e . pytest
python examples/cpu_demo.py     # packing and DPO on a tiny model, in seconds
pytest
```

## Models

| Family | Registry keys |
|---|---|
| Qwen3 | `qwen3-8b`, `qwen3-14b`, `qwen3-32b` |
| Qwen3.5 (MoE) | `qwen3.5-35b-a3b` |
| Gemma 4 | `gemma4-26b-a4b-it` (MoE), `gemma4-31b-it` |
| OLMo 2 and 3 | `olmo2-1124-7b`, `olmo2-1124-13b`, `olmo3-1025-7b`, `olmo3-1125-32b`, `olmo3-32b-think-dpo` |
| DeepSeek-R1-Distill | `deepseek-r1-distill-llama-8b` |

Other models need an entry in [`registry.py`](src/finetune_library/registry.py).

## Troubleshooting

| Problem | Try |
|---|---|
| Out of memory | `runtime.gradient_checkpointing: true`, a smaller `training.per_device_batch_size`, or `distributed.strategy: fsdp` |
| Model not found in the cache | run once with `HF_HUB_OFFLINE=0` |
| Data file not found | keep it in the repository folder or set `SHARED_DIR` |
| `messages` data fails on a base model | set `model.chat_template`; OLMo base models don't have one |
| Prepared data is rejected as stale | the source file changed; delete its folder in `data.cache_dir` |

## Documentation

- [Usage](docs/usage.md): Docker image, commands, model weights, SLURM
- [Training tasks](docs/training.md): packing, DPO, full fine-tuning, multi-node
- [Benchmarks](docs/benchmarks.md): speed, memory and correctness checks
- [Configs](configs): what is in each folder

## Related

[grpo-library](https://github.com/psidharth567/grpo-library) (reinforcement learning) and
[inference-library](https://github.com/psidharth567/inference-library) (serving, batch generation).

## License

[Apache-2.0](LICENSE). The image and prebuilt wheels include third-party software under their own
licenses.
