from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from finetune_library.config import (
    DataFormat,
    DistributedStrategy,
    ExperimentConfig,
    RuntimeBackend,
)
from finetune_library.distributed import DistributedContext
from finetune_library.registry import ModelSpec


@dataclass(frozen=True, slots=True)
class LoadedRuntime:
    model: nn.Module
    tokenizer: Any
    backend: RuntimeBackend
    attention: str
    revision: str
    model_kernels: str = "native"


def apply_chat_template_override(tokenizer: Any, config: ExperimentConfig) -> None:
    override = config.model.chat_template
    if override is not None:
        tokenizer.chat_template = override
    # Base models (OLMo 2/3 base, ...) ship no chat template: fail before tokenizing.
    uses_template = config.data.format in (DataFormat.MESSAGES, DataFormat.PREFERENCE)
    if uses_template and not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"{config.model.name} has no chat template, which data.format="
            f"{config.data.format.value} needs; set model.chat_template or use "
            "data.format prompt_completion/alpaca/text"
        )


def _cached_snapshot(
    repo_id: str,
    revision: str,
    cache_dir: str | None,
) -> str | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_config = try_to_load_from_cache(
            repo_id,
            "config.json",
            cache_dir=cache_dir,
            revision=revision,
        )
    except (OSError, ValueError):
        return None
    if isinstance(cached_config, str):
        # Keep the snapshot directory. Resolving the config symlink would
        # incorrectly return the content-addressed ``blobs/`` directory.
        return str(Path(cached_config).absolute().parent)
    return None


def _model_uses_liger_kernels(model: nn.Module) -> bool:
    """Return True when Liger Triton kernels are active in the module tree."""
    for module in model.modules():
        name = module.__class__.__name__
        if name.startswith("Liger"):
            return True
        module_path = getattr(module.__class__, "__module__", "")
        if module_path.startswith("liger_kernel"):
            return True
    return False


def _apply_liger_kernels(model: nn.Module, spec: ModelSpec) -> None:
    from liger_kernel import transformers as liger  # type: ignore[import-untyped]

    common = {
        "model": model,
        "cross_entropy": False,
        "fused_linear_cross_entropy": False,
        "rms_norm": True,
    }
    if spec.key.startswith("qwen3-"):
        liger.apply_liger_kernel_to_qwen3(rope=True, swiglu=True, **common)
    elif spec.key == "deepseek-r1-distill-llama-8b":
        liger.apply_liger_kernel_to_llama(rope=True, swiglu=True, **common)
    elif spec.key.startswith("olmo3-"):
        liger.apply_liger_kernel_to_olmo3(rope=True, swiglu=True, **common)
    elif spec.key.startswith("olmo2-"):
        liger.apply_liger_kernel_to_olmo2(rope=True, swiglu=True, **common)
    elif spec.key.startswith("qwen3.5-"):
        if spec.moe:
            apply = getattr(liger, "apply_liger_kernel_to_qwen3_5_moe", None)
        else:
            apply = getattr(liger, "apply_liger_kernel_to_qwen3_5", None)
        if callable(apply):
            # Qwen 3.5 hybrid GDN+attention blocks do not support Liger RoPE yet.
            apply(rope=False, swiglu=True, **common)
        else:
            raise ValueError(f"no Liger model-kernel profile for {spec.key}")
    elif spec.key.startswith("gemma4-"):
        liger.apply_liger_kernel_to_gemma4_text(rope=False, geglu=True, **common)
    else:
        raise ValueError(f"no Liger model-kernel profile for {spec.key}")


def select_attention(config: ExperimentConfig, spec: ModelSpec) -> str:
    requested = config.runtime.attention
    if requested != "auto":
        return requested
    for candidate in spec.attention_candidates:
        if candidate == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
            continue
        if candidate == "flash_attention_3" and importlib.util.find_spec("flash_attn_3") is None:
            continue
        return candidate
    return "sdpa"


def _load_native(
    config: ExperimentConfig,
    spec: ModelSpec,
    context: DistributedContext,
    revision: str,
    attention: str,
) -> tuple[nn.Module, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as transformers_logging

    previous_verbosity = transformers_logging.get_verbosity()
    if context.distributed:
        # Eight simultaneous progress bars and the expected multimodal-key
        # report obscure actionable errors. Exceptions still propagate.
        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()

    try:
        cached_snapshot = _cached_snapshot(
            spec.repo_id,
            revision,
            config.model.cache_dir,
        )
        if cached_snapshot is not None:
            snap = Path(cached_snapshot)
            has_weights = (
                any(snap.glob("model*.safetensors")) or (snap / "pytorch_model.bin").exists()
            )
            if not has_weights:
                cached_snapshot = None
        if cached_snapshot is None:
            # Optional flat local-weights directory (e.g. /weights/<ModelName>),
            # used only when FINETUNE_WEIGHTS_DIR is set explicitly.
            # TOOLKIT_WEIGHTS is the name used up to 1.4.0 (and set in that image).
            weights_dir = os.environ.get("FINETUNE_WEIGHTS_DIR") or os.environ.get(
                "TOOLKIT_WEIGHTS"
            )
            if weights_dir:
                cand = Path(weights_dir) / spec.repo_id.split("/")[-1]
                if cand.exists() and any(cand.glob("model*.safetensors")):
                    cached_snapshot = str(cand)
        model_source = cached_snapshot or spec.repo_id
        tokenizer_kwargs: dict[str, Any] = {
            "revision": revision,
            "cache_dir": config.model.cache_dir,
            "trust_remote_code": config.model.trust_remote_code,
        }
        if cached_snapshot is not None:
            # Let huggingface_hub resolve tokenizer assets from the repository
            # cache. A snapshot containing config/model files need not contain
            # every tokenizer file or optional SentencePiece asset.
            tokenizer_kwargs["local_files_only"] = True
        tokenizer = AutoTokenizer.from_pretrained(
            spec.repo_id,
            **tokenizer_kwargs,
        )
        apply_chat_template_override(tokenizer, config)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer defines neither pad_token_id nor eos_token_id")
            tokenizer.pad_token = tokenizer.eos_token

        common: dict[str, Any] = {
            "revision": revision,
            "cache_dir": config.model.cache_dir,
            "trust_remote_code": config.model.trust_remote_code,
            "dtype": torch.bfloat16,
            "attn_implementation": attention,
            "low_cpu_mem_usage": True,
        }
        if context.device.type == "cuda":
            common["device_map"] = {"": context.device}

        model: nn.Module
        if spec.text_only and spec.key.startswith("gemma4-"):
            from transformers import Gemma4ForCausalLM

            root_config = AutoConfig.from_pretrained(
                model_source,
                revision=revision,
                cache_dir=config.model.cache_dir,
                trust_remote_code=config.model.trust_remote_code,
            )
            text_config = root_config.get_text_config()
            text_config.use_cache = config.runtime.use_cache
            model = cast(
                nn.Module,
                Gemma4ForCausalLM.from_pretrained(
                    model_source,
                    config=text_config,
                    key_mapping={"model.language_model.": "model."},
                    **common,
                ),
            )
            cast(Any, model).tie_weights()
        elif spec.text_only and spec.key.startswith("gemma3-"):
            from transformers import Gemma3ForCausalLM

            root_config = AutoConfig.from_pretrained(
                model_source,
                revision=revision,
                cache_dir=config.model.cache_dir,
                trust_remote_code=config.model.trust_remote_code,
            )
            text_config = root_config.get_text_config()
            text_config.use_cache = config.runtime.use_cache
            model = cast(
                nn.Module,
                Gemma3ForCausalLM.from_pretrained(
                    model_source,
                    config=text_config,
                    key_mapping={"language_model.model.": "model."},
                    **common,
                ),
            )
            cast(Any, model).tie_weights()
        elif spec.text_only and spec.key.startswith("qwen3.5-"):
            from transformers import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

            causal_cls = Qwen3_5MoeForCausalLM if spec.moe else Qwen3_5ForCausalLM
            root_config = AutoConfig.from_pretrained(
                model_source,
                revision=revision,
                cache_dir=config.model.cache_dir,
                trust_remote_code=config.model.trust_remote_code,
            )
            text_config = root_config.get_text_config()
            text_config.use_cache = config.runtime.use_cache
            model = cast(
                nn.Module,
                causal_cls.from_pretrained(
                    model_source,
                    config=text_config,
                    **common,
                ),
            )
            cast(Any, model).tie_weights()
        else:
            model = cast(
                nn.Module,
                AutoModelForCausalLM.from_pretrained(model_source, **common),
            )
    finally:
        if context.distributed:
            transformers_logging.set_verbosity(previous_verbosity)
            transformers_logging.enable_progress_bar()
    return model, tokenizer


def _load_unsloth(
    config: ExperimentConfig,
    spec: ModelSpec,
    context: DistributedContext,
    revision: str,
) -> tuple[nn.Module, Any]:
    if not spec.unsloth_compatible:
        raise ValueError(f"{spec.key} is intentionally native-only")
    from unsloth import FastLanguageModel  # type: ignore[import-untyped]

    # A local snapshot avoids eight ranks independently probing the Hub and
    # makes production launches immune to API rate limits.
    model_name = _cached_snapshot(spec.repo_id, revision, config.model.cache_dir) or spec.repo_id

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        revision=revision,
        max_seq_length=config.training.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        device_map={"": context.device} if context.device.type == "cuda" else None,
        trust_remote_code=config.model.trust_remote_code,
        cache_dir=config.model.cache_dir,
        # Keep the registry's pinned upstream repository and revision. Unsloth
        # otherwise remaps to a mirror where that upstream commit does not
        # exist, invalidating a like-for-like benchmark.
        use_exact_model_name=True,
    )
    apply_chat_template_override(tokenizer, config)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def load_runtime(
    config: ExperimentConfig,
    spec: ModelSpec,
    context: DistributedContext,
) -> LoadedRuntime:
    revision = config.model.revision or spec.revision
    attention = select_attention(config, spec)
    backend = config.runtime.backend
    if backend == RuntimeBackend.AUTO:
        # Native is the correctness baseline. A benchmark result may explicitly
        # promote Unsloth in a checked-in model profile.
        backend = RuntimeBackend.NATIVE

    model_kernels: str = config.runtime.model_kernels
    if backend == RuntimeBackend.UNSLOTH:
        if context.strategy in {
            DistributedStrategy.HSDP,
            DistributedStrategy.FSDP,
        }:
            raise ValueError(
                "Unsloth is not qualified with FSDP2/HSDP; use runtime.backend=native "
                "for sharded layouts"
            )
        model, tokenizer = _load_unsloth(config, spec, context, revision)
        if model_kernels == "liger":
            raise ValueError("Liger model kernels cannot be combined with the Unsloth backend")
        model_kernels = "unsloth"
    else:
        model, tokenizer = _load_native(config, spec, context, revision, attention)
        if model_kernels == "auto":
            liger_supported = (
                spec.key.startswith("qwen3-")
                or spec.key.startswith("qwen3.5-")
                or spec.key.startswith("gemma4-")
                or spec.key.startswith(("olmo2-", "olmo3-"))
                or spec.key == "deepseek-r1-distill-llama-8b"
            )
            if liger_supported and importlib.util.find_spec("liger_kernel") is not None:
                try:
                    _apply_liger_kernels(model, spec)
                    model_kernels = "liger"
                except Exception:
                    model_kernels = "native"
            else:
                model_kernels = "native"
        elif model_kernels == "liger":
            _apply_liger_kernels(model, spec)

    cast(Any, model).config.use_cache = config.runtime.use_cache
    if config.runtime.gradient_checkpointing:
        cast(Any, model).gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        enable_inputs = getattr(model, "enable_input_require_grads", None)
        if callable(enable_inputs):
            enable_inputs()
    return LoadedRuntime(
        model=model,
        tokenizer=tokenizer,
        backend=backend,
        attention=attention,
        revision=revision,
        model_kernels=model_kernels,
    )


def _maybe_compile_grouped_moe(
    model: nn.Module, mode: str, *, expert_parallel_size: int = 1, enabled: bool = True
) -> None:
    if expert_parallel_size > 1 or not enabled:
        return
    try:
        import finetune_library.lora as lora_mod

        orig = getattr(lora_mod, "_grouped_linear", None)
        if orig is not None and not getattr(orig, "_is_compiled", False):
            try:
                compiled = torch.compile(orig, mode=mode, dynamic=False, fullgraph=False)
                compiled._is_compiled = True  # type: ignore[attr-defined]
                lora_mod._grouped_linear = compiled  # type: ignore[assignment]
            except Exception:
                pass
    except Exception:
        pass


def maybe_compile(
    model: nn.Module,
    config: ExperimentConfig,
    *,
    expert_parallel_size: int = 1,
    model_kernels: str = "native",
) -> nn.Module:
    if not config.runtime.torch_compile:
        return model
    # Liger patches HF modules in-place (class names stay Gemma4*/Qwen3*), so also
    # consult the resolved kernel profile from load_runtime.
    if model_kernels == "liger" or _model_uses_liger_kernels(model):
        return model
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    try:
        torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
        torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        import torch._inductor.config as inductor_config  # type: ignore[import-untyped]

        uses_grouped_mm = config.runtime.experts == "grouped_mm"
        # torch._grouped_mm inside inductor cudagraphs fails stride checks on
        # Gemma MoE (reduce-overhead mode). Keep compile but disable cudagraphs.
        inductor_config.triton.cudagraphs = not uses_grouped_mm
        inductor_config.coordinate_descent_tuning = True
        inductor_config.epilogue_fusion = True
        inductor_config.triton.unique_kernel_names = True
        inductor_config.fx_graph_cache = True
        inductor_config.triton.max_tiles = 2
        inductor_config.benchmark_kernel = True  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        torch._dynamo.config.suppress_errors = False  # type: ignore[attr-defined]
        torch._dynamo.config.cache_size_limit = 64  # type: ignore[attr-defined]
    except Exception:
        pass
    scope = getattr(config.runtime, "compile_scope", "full")
    if config.runtime.experts == "grouped_mm" and scope in {"full", "blocks"}:
        # Inductor cannot lower torch._grouped_mm inside compiled decoder blocks.
        scope = "loss_only"
    compile_mode = config.runtime.compile_mode
    if config.runtime.experts == "grouped_mm" and compile_mode == "reduce-overhead":
        # reduce-overhead captures inductor CUDA graphs that break on torch._grouped_mm.
        compile_mode = "default"
    compile_kwargs = {
        "mode": compile_mode,
        "dynamic": False,
        "fullgraph": False,
    }
    if scope == "loss_only":
        if hasattr(model, "lm_head"):
            try:
                model.lm_head = torch.compile(
                    model.lm_head,
                    mode=compile_mode,
                    dynamic=False,
                    fullgraph=True,
                )
            except Exception:
                pass
        return model
    if scope == "blocks":
        from finetune_library.moe_parallel import is_expert_unit

        blocks = None
        for attr in ("model", "language_model", "model.layers", "layers"):
            try:
                candidate = model
                for part in attr.split("."):
                    candidate = getattr(candidate, part)
                if isinstance(candidate, torch.nn.ModuleList):
                    blocks = candidate
                    break
            except Exception:
                continue
        if blocks is None:
            for mod in model.modules():
                if isinstance(mod, torch.nn.ModuleList) and len(mod) > 4:
                    blocks = mod
                    break
        if blocks is not None:
            for i, block in enumerate(blocks):
                if expert_parallel_size > 1:
                    for child_name, child in block.named_children():
                        if is_expert_unit(child):
                            continue
                        try:
                            setattr(block, child_name, torch.compile(child, **compile_kwargs))
                        except Exception:
                            pass
                else:
                    try:
                        blocks[i] = torch.compile(block, **compile_kwargs)
                    except Exception:
                        pass
        _maybe_compile_grouped_moe(
            model,
            compile_mode,
            expert_parallel_size=expert_parallel_size,
            enabled=config.runtime.experts != "grouped_mm",
        )
        return model
    compiled = cast(
        nn.Module,
        torch.compile(model, mode=compile_mode, dynamic=False, fullgraph=False),
    )
    _maybe_compile_grouped_moe(
        compiled,
        compile_mode,
        expert_parallel_size=expert_parallel_size,
        enabled=config.runtime.experts != "grouped_mm",
    )
    return compiled
