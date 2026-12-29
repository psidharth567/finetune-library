# Training tasks

## SFT packing

With `task: sft` and `data.packing: true` (see
`configs/examples/qwen3-8b-sft-packed.yaml`):

- **Whole examples only.** Examples are bin-packed (best-fit decreasing)
  into windows of at most `training.max_seq_length` tokens. An example is
  never split across windows; if it does not fit in any open window it starts
  a new one. `drop_remainder` does not apply.
- **Isolated.** `packing_isolation` resolves to `attention` (an explicit
  `none` is rejected). Batches are padding-free with `position_ids`
  restarting at 0 per example: flash attention runs varlen, sdpa/eager get a
  block-diagonal causal mask, and Qwen3.5's gated-delta-net layers receive
  the example boundaries (`seq_idx` / `cu_seqlens`). The label at each
  example start is ignored, so no example predicts the next one.
- **Never truncated.** SFT examples longer than `max_seq_length` are dropped
  (`data.sft_overlength: drop`, the default; counted and reported by
  `prepare-data`) or fail preparation (`sft_overlength: error`). This applies
  to unpacked SFT too. `chunk_long_examples` is CPT-only.

CPT packing is unchanged (stream packing, truncation/chunking as configured).

Verified on real weights (8xH100, bf16 unless noted), packing 37 chat
examples into 4k-token windows: randomizing every *other* example in a
window changes an example's per-token loss by exactly 0 — Qwen3-8B (sdpa,
FA2), Gemma4-26B (sdpa, eager), Qwen3.5-35B-A3B (FA3 + GDN) — versus up to
36 nats/token without isolation. In fp32, packed vs each example alone agrees
to 2e-4 (Qwen3-8B sdpa/eager). GPU tests: `tests/test_packed_isolation_gpu.py`;
real-model check: `tests/multigpu/packed_sft_parity.py`.

Under sdpa/eager the packed mask is a dense L x L boolean over the flattened
batch (L = per_device_batch_size x max_seq_length), so prefer flash attention
for long SFT sequences.

## DPO (offline preference optimization)

`task: dpo` trains a LoRA adapter on fixed (prompt, chosen, rejected) pairs
(Rafailov et al. 2023). No generation happens during training. Example:
`configs/examples/qwen3-8b-dpo.yaml`.

- **Data** (`data.format: preference`, JSONL): `prompt` is a string or a
  message list; `chosen`/`rejected` are response strings or message lists.
  Tulu/Olmo preference sets, whose `chosen`/`rejected` repeat the prompt
  turns as `[user, assistant]`, load as-is. Both sides must share the same
  prompt. Only the final assistant turn is supervised.
- **Never truncated.** A pair with either side longer than
  `training.max_seq_length` is dropped (`data.sft_overlength: drop`) or
  rejected (`error`). Pairs whose two sides tokenize identically are dropped.
  Check `prep_stats.json` after `prepare-data`.
- **Reference model = the frozen base.** The adapter is switched off for a
  no-grad reference pass, so no second copy of the weights is held. The
  reference runs the same kernels as the policy minus the LoRA deltas, so a
  fresh adapter starts at loss exactly ln 2 with margin 0.
- **Batches** are padding-free: each micro-batch of
  `per_device_batch_size` pairs becomes one row with per-sequence
  `position_ids` (the isolated layout packed SFT uses). The LM head only
  sees supervised positions, in `preference.logprob_chunk_tokens` chunks.
- **Loss** (`preference:`): `beta` (0.1), `loss_type` `sigmoid | ipo | hinge`,
  `label_smoothing` (sigmoid only), and `sft_weight` (NLL on chosen, off).
  The loss is averaged over pairs across all ranks.
- **Metrics** (`metrics.jsonl`) are pair means: `rewards_chosen`,
  `rewards_rejected`, `rewards_margin`, `rewards_accuracy`, `logps_chosen`,
  `logps_rejected`, plus `pairs`/`pairs_per_second`. `tokens` counts chosen
  and rejected input tokens; each gets a reference and a policy forward.
- **Not supported yet:** `runtime.torch_compile`,
  `runtime.loss: fused_linear_cross_entropy` (the fused kernel assumes
  uniform token weights), and `flex_attention`.

Pairs can come from any source. `scripts/build_pairs.py` (standard library
only) turns `inference batch` outputs into pairs, either best vs worst of N
samples under a reward file (the same file grpo-library takes as
`reward.path`), or strong vs weak model responses (Olmo 3 "delta learning").

Measured on 8xH100, Qwen3-8B DDP, FA2, gradient checkpointing, LoRA r32. One
epoch was 8,024 Olmo-2 13B preference pairs (the first 8,192 rows of one
shuffled shard), `max_seq_length` 4096, 128 pairs per step, lr 5e-5,
beta 0.1, `logprob_chunk_tokens` 1024. It ran at 38k tok/s median with a
24.7 GiB peak. Held-out reward accuracy on 1,009 unseen pairs from the same
shard was 76.4%, and loss went from 0.693 to 0.501. The base-model control is
exactly ln 2 by construction.

Qwen3.5-35B-A3B FSDP+EP4 (FA3, gradient checkpointing, 1024 tokens per side)
fits at 74 GiB with the default `logprob_chunk_tokens: 256`; 1024 ran out of
memory. It is close to the 80 GiB limit, so lower `max_seq_length` or the
chunk if it fails.

## Full fine-tuning (`lora: null`)

Set `lora: null` to train every weight instead of a LoRA adapter, for `sft`,
`cpt` and `dpo`, on any registered model.

- **Precision:** fp32 master weights and optimizer state
  (`precision.master_dtype: float32`, the default), bf16 compute through the
  FSDP mixed-precision policy. The output is a bf16 Hugging Face checkpoint
  (`final/`, 5 GB safetensors shards) that vLLM serves directly; there is no
  merge step. Checkpoints also keep per-rank shards so `train` can resume.
- **Requires** `distributed.strategy` `fsdp` or `hsdp` (`auto` picks FSDP),
  an explicit `optimizer.learning_rate`, and no
  `runtime.loss: fused_linear_cross_entropy` or expert parallelism.
- **Memory:** gradients are reduce-scattered after every micro-batch, so
  gradient accumulation does not hold an unsharded gradient. OLMo-2-13B
  peaks at 35 GiB per GPU on 8xH100 (seq 4096, gradient checkpointing).
- **DPO reference:** a frozen copy of the starting policy, so the step-1 loss
  is exactly ln 2. This doubles weight memory (bf16 reference, sharded).
- **Schedule:** `scheduler.name: linear` (warm-up, then linear decay to 0)
  matches the Tulu-3/OLMo-2 recipes.
- **Throughput:** OLMo-2-13B SFT ran at 18.5k tok/s on 1 node and 32k tok/s
  on 2 nodes (HSDP).

### Multi-node

`NNODES>1` makes `scripts/run.sh` launch
`scripts/production/launch-multi-node.sh` (torchrun, static rendezvous) with
host networking and InfiniBand. Run it once per node with the same
`NNODES`/`MASTER_ADDR`/`MASTER_PORT` and that node's `NODE_RANK`. For full
fine-tuning use `distributed.strategy: hsdp` with `shard_size: 8` and
`replicate_size: <NNODES>` (shard
within a node, replicate across nodes); LoRA works with DDP.

## OLMo base models

`olmo3-1125-32b`, `olmo3-1025-7b`, `olmo2-1124-13b` and `olmo2-1124-7b` are
pretrained base checkpoints without a chat template. CPT (`text`) and SFT with
`prompt_completion`/`alpaca` work as-is; `messages` SFT and DPO need
`model.chat_template` (they fail at load time otherwise). OLMo 2 has a 4,096
token context.

Measured 2026-09-30 (`configs/benchmarks/olmo{2,3}-*`, bf16, fused loss),
native vs Liger model kernels: OLMo-3-7B 77.5k -> 97.1k tok/s, OLMo-2-7B
77.6k -> 102k, OLMo-2-13B 44.5k -> 57.2k, OLMo-3-32B 15.7k -> 18.0k. Liger
matches native on real text (step-1 loss within 2e-4, step-10 within 0.3%),
so `model_kernels: auto` picks Liger for all `olmo2-*`/`olmo3-*` keys,
including `olmo3-32b-think-dpo` (15.7k -> 18.0k tok/s, [benchmarks](benchmarks.md)).

## Opt-in knobs (off by default)

- `distributed.reshard_after_forward`, `distributed.fsdp_prefetch_layers`,
  `distributed.ddp_static_graph` — measured no win (or slower) on our
  workloads.
- `data.packing_isolation: attention` (CPT) — padding-free isolated packing
  (any attention except `flex_attention`). ~4% slower on packed data, but
  avoids cross-document attention. Always on for packed SFT.
