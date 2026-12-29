"""Two correctness properties of the library, checked on a laptop CPU in a few seconds.

    python examples/cpu_demo.py      # tiny random-weight Llama, no downloads

1. Packed SFT: an example's loss must not depend on what it was packed with.
2. DPO: a fresh adapter equals its reference, so step-0 loss is exactly ln 2; training then
   raises the preference margin while the reference stays fixed.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from finetune_library.config import DistributedStrategy, LoraSettings, PreferenceConfig
from finetune_library.data import IGNORE_INDEX, CausalCollator, pack_whole_examples
from finetune_library.dpo import STAT_NAMES, PreferenceCollator, PreferenceModel
from finetune_library.lora import inject_lora
from finetune_library.registry import ModelSpec

VOCAB = 128


def tiny_model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    return LlamaForCausalLM(config)


def example(length: int, seed: int) -> dict[str, list[int]]:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, VOCAB, (length,), generator=generator).tolist()
    return {"input_ids": ids, "labels": [IGNORE_INDEX] * (length // 3) + ids[length // 3 :]}


@torch.no_grad()
def token_losses(model, batch) -> torch.Tensor:
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    logits = model(**inputs, use_cache=False).logits[0, :-1]
    return F.cross_entropy(logits, batch["labels"][0, 1:], reduction="none")


def packing_isolation() -> None:
    model = tiny_model().eval()
    collate = CausalCollator(
        SimpleNamespace(pad_token_id=0), max_length=96, packing_isolation="attention"
    )
    kept = example(40, seed=1)
    print("1. Packed SFT: change in the last example's loss when its neighbour changes")
    for label, isolated in (("one long sequence", False), ("isolated (library)", True)):
        losses = []
        for neighbour in (example(50, seed=2), example(50, seed=3)):
            batch = collate(pack_whole_examples([neighbour, kept], max_length=96))
            if not isolated:
                batch["position_ids"] = torch.arange(batch["input_ids"].shape[1])[None]
            losses.append(token_losses(model, batch)[-39:])
        change = (losses[0] - losses[1]).abs().max().item()
        print(f"   {label:20s} max |change| per token = {change:.1e} nats")
        assert (change < 1e-5) == isolated


def dpo_reference() -> None:
    spec = ModelSpec(
        key="tiny",
        repo_id="tiny",
        revision="0" * 40,
        architecture="dense",
        layer_class="LlamaDecoderLayer",
        preferred_strategy=DistributedStrategy.DDP,
    )
    policy, _ = inject_lora(
        tiny_model().bfloat16(), spec, LoraSettings(rank=8, alpha=16, expert_rank=2)
    )
    policy = policy.float()  # inject_lora expects bf16; fp32 makes the check exact
    model = PreferenceModel(policy, PreferenceConfig(beta=0.1))
    pairs = []
    for i in range(8):
        chosen, rejected = example(24, seed=10 + i), example(24, seed=50 + i)
        rejected["input_ids"][:8] = chosen["input_ids"][:8]  # shared prompt
        pairs.append({f"chosen_{k}": v for k, v in chosen.items()})
        pairs[-1].update({f"rejected_{k}": v for k, v in rejected.items()})
    batch = PreferenceCollator()(pairs)
    count = torch.tensor(float(len(pairs)))
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-3)

    print("2. DPO on 8 fixed pairs")
    history = []
    for step in range(41):
        loss = model(**batch, num_items_in_batch=count).loss
        stats = dict(zip(STAT_NAMES, (model.last_stats / count).tolist(), strict=True))
        history.append(loss.item())
        if step % 20 == 0:
            print(
                f"   step {step:2d}  loss {loss.item():.7f}  margin {stats['rewards_margin']:+.3f}"
                f"  accuracy {stats['rewards_accuracy']:.2f}"
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"   ln 2 =     {math.log(2):.7f}")
    assert abs(history[0] - math.log(2)) < 1e-6
    assert history[-1] < history[0]


if __name__ == "__main__":
    packing_isolation()
    dpo_reference()
