# finetune-library

Fine-tune language models from 0.6B to 35B, on one GPU or many, from a single YAML file.

- **Three tasks:** continued pretraining, supervised fine-tuning (SFT) and DPO.
- **LoRA or full weights**, for dense and mixture-of-experts models.
- **Tuned configs for 12 larger models**, with pinned revisions. Qwen3-8B trains at 98k tokens/s on 8x H100.
- **A prebuilt Docker image** with all the compiled kernels, so there is nothing to build.
- **Standard outputs:** a PEFT adapter or a Hugging Face checkpoint that vLLM can serve.

## Requirements

| To do this | You need |
|---|---|
| Train | Linux, Docker with the NVIDIA Container Toolkit, an NVIDIA GPU with bf16 support (RTX 30 series, A100 or newer) |
| Run the demo and tests | Python 3.12, no GPU |

The configs in `configs/models/` are tuned for 8x H100 80 GB. For fewer GPUs, put `GPUS=0` (or `GPUS=0,1`)
in front of any `scripts/run.sh` command. The memory needed per GPU stays the same, so pick a model that
fits. On a consumer GPU, start with the 0.6B example:

```bash
GPUS=0 HF_HUB_OFFLINE=0 scripts/run.sh configs/examples/qwen3-0.6b-sft.yaml train
```

GeForce cards need driver 570 or newer. Qwen3.5-35B-A3B needs at least 4 H100 or H200 GPUs.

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

## Attention kernels

The image includes FlashAttention 2 and 3. Choose with `runtime.attention`:

| Value | GPUs | Use it for |
|---|---|---|
| `sdpa` | all | the default in most configs; uses PyTorch's built-in kernels |
| `flash_attention_2` | RTX 30 series, A100 and newer | packed SFT and DPO, especially with long sequences |
| `flash_attention_3` | H100 and H200 | the same as FlashAttention 2, on these GPUs; the default for Qwen3.5 |

With packed data, `sdpa` builds a mask that grows with the square of the sequence length, and
FlashAttention doesn't. Both FlashAttention versions can be used with every model here except Gemma 4, whose
attention heads are too large for them, so it needs `sdpa`.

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
| Qwen3 | `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b`, `qwen3-8b` (each also with `-base`), `qwen3-14b`, `qwen3-32b` |
| Llama 3 | `llama-3.2-1b`, `llama-3.2-3b`, `llama-3.1-8b` (each also with `-instruct`) |
| Qwen3.5 (MoE) | `qwen3.5-35b-a3b` |
| Gemma 4 | `gemma4-26b-a4b-it` (MoE), `gemma4-31b-it` |
| OLMo 2 and 3 | `olmo2-1124-7b`, `olmo2-1124-13b`, `olmo3-1025-7b`, `olmo3-1125-32b`, `olmo3-32b-think-dpo` |
| DeepSeek-R1-Distill | `deepseek-r1-distill-llama-8b` |

Llama models are gated: accept the license on Hugging Face and set `HF_TOKEN`. The base models have no
chat template, so use `text` or `prompt_completion` data with them.

Other models need an entry in [`registry.py`](src/finetune_library/registry.py).

## Good to know

- **Merge with `finetune-lib merge`, not PEFT's `merge_and_unload`,** for Gemma 4, Llama 3.2 and Qwen3 up to
  4B. Their embedding and LM head share one matrix, and PEFT adds the adapter to it twice.
- **The first DPO loss must be 0.6931 (ln 2).** The policy starts equal to its reference, so any other value
  means the setup is wrong, not that training is off to a good start.
- **Benchmark for at least 30 minutes.** Some kernels win a 50-step test and then slow down.
- **Don't combine `torch_compile` with Liger kernels.** The combination can hang, so the library skips
  compilation when Liger is active.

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
