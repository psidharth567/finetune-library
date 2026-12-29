"""Small Llama and Qwen3 models tie the embedding to the LM head, unlike the 8B models.

Tiny random models with the same architecture flags check that LoRA training, DPO, packing and
merging handle the shared matrix. CPU only.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from finetune_library.config import LoraSettings, PreferenceConfig
from finetune_library.dpo import PreferenceCollator, PreferenceModel
from finetune_library.lora import consolidate_tied_lora_gradients, inject_lora
from finetune_library.merge import merge_adapter
from finetune_library.registry import resolve_model

SMALL = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 96,
    "max_position_embeddings": 256,
    "attn_implementation": "sdpa",
}
LLAMA3_ROPE = {
    "rope_type": "llama3",
    "rope_theta": 500000.0,
    "factor": 32.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    "original_max_position_embeddings": 128,
}


def _model(key: str) -> torch.nn.Module:
    torch.manual_seed(0)
    tied = key != "llama-3.1-8b"
    if key.startswith("llama"):
        config = LlamaConfig(**SMALL, tie_word_embeddings=tied, rope_parameters=LLAMA3_ROPE)
        return LlamaForCausalLM(config)
    return Qwen3ForCausalLM(Qwen3Config(**SMALL, head_dim=32, tie_word_embeddings=tied))


def _to_fp32(policy: torch.nn.Module) -> torch.nn.Module:
    """Upcast for exact comparisons. ``.float()`` alone would separate tied adapter matrices."""
    groups: dict[int, list[torch.nn.Parameter]] = {}
    for parameter in policy.parameters():
        if parameter.requires_grad:
            groups.setdefault(parameter.untyped_storage().data_ptr(), []).append(parameter)
    policy.float()
    for source, *tied in groups.values():
        for parameter in tied:
            parameter.data = source.data.T
    return policy


def _policy(key: str) -> torch.nn.Module:
    policy, audit = inject_lora(
        _model(key).bfloat16(), resolve_model(key), LoraSettings(rank=4, alpha=8, expert_rank=2)
    )
    assert audit is not None
    return _to_fp32(policy)


KEYS = ["llama-3.2-1b", "llama-3.1-8b", "qwen3-0.6b"]


@pytest.mark.parametrize("key", KEYS)
def test_lora_trains_and_leaves_the_base_unchanged(key: str) -> None:
    policy = _policy(key)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    shared = len(trainable) - len({p.untyped_storage().data_ptr() for p in trainable})
    assert shared == (0 if key == "llama-3.1-8b" else 2)  # both halves of the tied adapter
    base = {n: p.detach().clone() for n, p in policy.named_parameters() if not p.requires_grad}
    ids = torch.randint(1, 96, (4, 24), generator=torch.Generator().manual_seed(1))
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for _ in range(30):
        loss = policy(input_ids=ids, labels=ids).loss
        optimizer.zero_grad()
        loss.backward()
        consolidate_tied_lora_gradients(policy)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0]
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            assert torch.equal(parameter, base[name]), name


@pytest.mark.parametrize("key", KEYS)
def test_merged_model_matches_the_adapter_and_reloads(key: str, tmp_path: Path) -> None:
    """PEFT alone adds a tied embedding adapter twice; merge_adapter must add it once."""
    policy = _policy(key).eval()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter.normal_(std=0.02, generator=generator)
        ids = torch.randint(1, 96, (2, 16), generator=generator)
        adapted = policy(input_ids=ids).logits
        with policy.disable_adapter():
            plain = policy(input_ids=ids).logits
        merged = merge_adapter(policy)
        logits = merged(input_ids=ids).logits
        merged.save_pretrained(tmp_path)
        reloaded = type(merged).from_pretrained(tmp_path, dtype=torch.float32)
    assert (adapted - plain).abs().max() > 1e-3  # the adapter does something
    torch.testing.assert_close(logits, adapted, atol=1e-5, rtol=1e-4)
    for name, tensor in reloaded.state_dict().items():
        assert torch.equal(tensor, merged.state_dict()[name]), name
    assert merged.config.tie_word_embeddings is (key != "llama-3.1-8b")


@pytest.mark.parametrize("key", KEYS)
def test_dpo_starts_at_ln2(key: str) -> None:
    generator = torch.Generator().manual_seed(3)
    row = {}
    for side in ("chosen", "rejected"):
        ids = torch.randint(1, 96, (12,), generator=generator).tolist()
        row |= {f"{side}_input_ids": ids, f"{side}_labels": [-100] * 4 + ids[4:]}
    model = PreferenceModel(_policy(key), PreferenceConfig())
    loss = model(**PreferenceCollator()([row]), num_items_in_batch=torch.tensor(1.0)).loss
    assert loss.item() == pytest.approx(math.log(2), abs=1e-6)
