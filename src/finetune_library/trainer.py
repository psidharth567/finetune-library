from __future__ import annotations

import copy
import json
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, DistributedSampler

from finetune_library.checkpoint import (
    load_adapter,
    load_full_model_state,
    load_training_state,
    save_checkpoint,
    save_final_weights,
)
from finetune_library.config import DataFormat, ExperimentConfig, Task
from finetune_library.data import (
    CausalCollator,
    cache_key,
    count_loss_tokens,
    load_prepared,
    prepare_to_disk,
)
from finetune_library.distributed import (
    DistributedContext,
    initialize_distributed,
    maybe_no_sync,
    wrap_model,
)
from finetune_library.dpo import (
    PREFERENCE_COLUMNS,
    STAT_NAMES,
    PreferenceCollator,
    PreferenceModel,
    count_pairs,
)
from finetune_library.logging_utils import EventLogger, setup_training_logger
from finetune_library.lora import consolidate_tied_lora_gradients, inject_lora
from finetune_library.loss import build_training_model
from finetune_library.moe_parallel import (
    build_moe_layout,
    resolve_num_experts,
    slice_expert_parameters,
)
from finetune_library.optim import build_optimizer, build_scheduler
from finetune_library.packed_linear_attention import patch_linear_attention_for_packing
from finetune_library.registry import resolve_model
from finetune_library.runtime import load_runtime, maybe_compile
from finetune_library.tracking import TrackingSession


@dataclass(slots=True)
class TrainPosition:
    step: int = 0
    epoch: int = 0
    batch_in_epoch: int = 0


@dataclass(slots=True)
class PendingStepMetric:
    step: int
    global_tokens: torch.Tensor
    global_loss_sum: torch.Tensor
    grad_norm: torch.Tensor | float | None
    data_seconds: float
    warmup: bool
    learning_rate: float
    started_at: float
    cpu_seconds: float
    start_event: Any = None
    end_event: Any = None
    # task=dpo: global sums of dpo.STAT_NAMES; global_tokens then counts pairs.
    preference_sums: torch.Tensor | None = None

    def resolve(self, device: torch.device) -> dict[str, Any]:
        if self.end_event is not None:
            self.end_event.synchronize()
            step_seconds = float(self.start_event.elapsed_time(self.end_event) / 1000.0)
        else:
            step_seconds = self.cpu_seconds
        tokens = float(self.global_tokens.item())
        if tokens <= 0:
            raise ValueError("an optimizer step contains no trainable labels")
        loss = float((self.global_loss_sum / self.global_tokens).item())
        grad_norm = (
            float(self.grad_norm.item())
            if isinstance(self.grad_norm, torch.Tensor)
            else self.grad_norm
        )
        if not math.isfinite(loss) or (grad_norm is not None and not math.isfinite(grad_norm)):
            raise FloatingPointError(f"non-finite training state at step {self.step}")
        metric = {
            "step": self.step,
            "loss": loss,
            "learning_rate": self.learning_rate,
            "grad_norm": grad_norm,
            "tokens": int(tokens),
            "tokens_per_second": tokens / step_seconds,
            "step_seconds": step_seconds,
            "data_seconds": self.data_seconds,
            "peak_memory_gib": (
                torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0
            ),
            "peak_allocated_memory_gib": (
                torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            ),
            "warmup": self.warmup,
            "elapsed_seconds": time.perf_counter() - self.started_at,
        }
        if self.preference_sums is not None:
            sums = dict(zip(STAT_NAMES, self.preference_sums.tolist(), strict=True))
            processed = sums.pop("tokens")
            sums.pop("loss")  # already reported as the global pair mean
            metric["pairs"] = int(tokens)
            metric["pairs_per_second"] = tokens / step_seconds
            # Input tokens of every chosen and rejected sequence (each runs a
            # reference and a policy forward).
            metric["tokens"] = int(processed)
            metric["tokens_per_second"] = processed / step_seconds
            for name, value in sums.items():
                metric[name] = value / tokens
        return metric


def _seed_everything(seed: int, rank: int) -> None:
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed + rank)


def _prepare_dataset(
    config: ExperimentConfig,
    tokenizer: Any,
    context: DistributedContext,
):
    if config.task == Task.DPO:
        prepared = Path(config.data.cache_dir) / cache_key(config, tokenizer)
        if context.is_main:
            prepare_to_disk(config, tokenizer, prepared)
        context.barrier()
        return load_prepared(prepared, PREFERENCE_COLUMNS)
    source = Path(config.data.path) if config.data.path else None
    is_prepared = (
        config.data.format == DataFormat.TOKENIZED
        and source is not None
        and source.is_dir()
        and (source / "dataset_info.json").exists()
    )
    if is_prepared:
        assert source is not None
        prepared = source
    else:
        prepared = Path(config.data.cache_dir) / cache_key(config, tokenizer)
        if context.is_main:
            prepare_to_disk(config, tokenizer, prepared)
        context.barrier()
    return load_prepared(prepared)


def _make_loader(
    config: ExperimentConfig,
    tokenizer: Any,
    dataset: Any,
    context: DistributedContext,
) -> tuple[DataLoader, DistributedSampler[Any] | None]:
    sampler: DistributedSampler[Any] | None = None
    shuffle = True
    if context.data_parallel_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=context.data_parallel_size,
            rank=context.data_parallel_rank,
            shuffle=True,
            seed=config.training.seed,
            drop_last=True,
        )
        shuffle = False
    workers = config.training.dataloader_workers
    collate_fn: Any = (
        PreferenceCollator()
        if config.task == Task.DPO
        else CausalCollator(
            tokenizer, config.training.max_seq_length, packing_isolation=config.packing_isolation()
        )
    )
    loader = DataLoader(
        dataset,
        batch_size=config.training.per_device_batch_size,
        sampler=sampler,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=workers,
        pin_memory=context.device.type == "cuda",
        persistent_workers=workers > 0,
        prefetch_factor=config.training.prefetch_factor if workers > 0 else None,
        drop_last=True,
    )
    return loader, sampler


def _total_steps(config: ExperimentConfig, loader: DataLoader) -> int:
    available = len(loader) // config.training.gradient_accumulation_steps
    if available < 1:
        raise ValueError(
            "dataset has fewer full batches than gradient_accumulation_steps; "
            "reduce the accumulation or add data"
        )
    if config.training.max_steps:
        return config.training.max_steps
    return available * config.training.num_epochs


def _next_group(
    iterator: Any,
    accumulation_steps: int,
) -> list[dict[str, torch.Tensor]]:
    batches: list[dict[str, torch.Tensor]] = []
    for _ in range(accumulation_steps):
        try:
            batches.append(next(iterator))
        except StopIteration:
            return []
    return batches


def _move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        name: tensor.to(device=device, non_blocking=device.type == "cuda")
        for name, tensor in batch.items()
    }


def _write_metric(
    output_dir: Path,
    metric: dict[str, Any],
    *,
    write_jsonl: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if write_jsonl:
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metric, sort_keys=True) + "\n")


def _debug_memory(context: DistributedContext, label: str) -> None:
    import os

    if (
        os.environ.get("FINETUNE_DEBUG_MEMORY")
        and context.is_main
        and context.device.type == "cuda"
    ):
        print(
            f"[memory] {label}: allocated={torch.cuda.memory_allocated(context.device) / 2**30:.2f} GiB "
            f"peak={torch.cuda.max_memory_allocated(context.device) / 2**30:.2f} GiB",
            flush=True,
        )


def run_training(config: ExperimentConfig, *, benchmark: bool = False) -> dict[str, Any]:
    spec = resolve_model(config.model.name)
    context = initialize_distributed(config.distributed, spec, full_finetune=config.full_finetune)
    output_dir = Path(config.training.output_dir)
    logger = setup_training_logger(output_dir, config.logging, rank=context.rank)
    events = EventLogger(output_dir, config.logging, rank=context.rank)
    tracking = TrackingSession(config, rank=context.rank)
    try:
        # Seed every rank identically while the model and LoRA adapters are
        # initialized. DDP would broadcast rank 0's parameters anyway, but
        # FSDP2/HSDP/EP never broadcast: per-rank seeds there gave every shard
        # and every replica a different LoRA init (HSDP replicas and
        # FSDP-ignored replicated adapters then disagreed for the whole run).
        # Per-rank seeds are restored below, before training starts.
        _seed_everything(config.training.seed, 0)
        if config.precision.allow_tf32 and context.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True

        runtime = load_runtime(config, spec, context)
        _debug_memory(context, "model loaded")
        if config.packing_isolation() == "attention":
            # Isolated packing: softmax attention is isolated by position_ids;
            # linear-attention (GDN) layers need the boundaries passed explicitly.
            patched = patch_linear_attention_for_packing(runtime.model)
            if patched and context.is_main:
                logger.info(
                    "packed-sequence isolation: patched %s linear-attention layers", patched
                )
        moe_layout = None
        if spec.moe and context.expert_parallel_size > 1:
            num_experts = resolve_num_experts(runtime.model, spec.num_experts)
            moe_layout = build_moe_layout(
                num_experts=num_experts,
                expert_parallel_size=context.expert_parallel_size,
                mesh=context.mesh,
                a2a_backend=config.runtime.moe_a2a_backend,
            )
            context.moe_layout = moe_layout
            sliced = slice_expert_parameters(runtime.model, moe_layout)
            if context.is_main:
                logger.info(
                    "MoE EP enabled: ep_size=%s sliced_modules=%s local_experts=%s a2a=%s",
                    moe_layout.expert_parallel_size,
                    sliced,
                    moe_layout.local_num_experts,
                    moe_layout.a2a_backend,
                )
        dpo = config.task == Task.DPO
        reference_model = None
        if config.full_finetune:
            peft_model = runtime.model
            if dpo:
                # Frozen copy of the initial weights. A deepcopy, not a second
                # load: kernel patches (Liger) applied at load time differ
                # between a first and a later load (class-level patches catch
                # modules a later load constructs, e.g. OLMo-2's q/k norms), and
                # any kernel difference breaks the exact step-1 loss of ln 2.
                reference_model = copy.deepcopy(peft_model)
                reference_model.requires_grad_(False)
            peft_model.requires_grad_(True)
            master_dtype = (
                torch.float32 if config.precision.master_dtype == "float32" else torch.bfloat16
            )
            trainable_parameters = sum(p.numel() for p in peft_model.parameters())
            trainable_dtype: Any = master_dtype
            audit_dict: dict[str, Any] = {
                "finetune": "full",
                "master_dtype": str(master_dtype),
                "trainable_tensors": sum(1 for _ in peft_model.parameters()),
                "trainable_parameters": trainable_parameters,
            }
            audit_text = (
                f"Full fine-tuning: trainable_parameters={trainable_parameters:,} "
                f"master_dtype={master_dtype}"
            )
        else:
            master_dtype = None
            peft_model, audit = inject_lora(
                runtime.model,
                spec,
                config.lora,
                expert_implementation=config.runtime.experts,
                moe_layout=moe_layout,
            )
            if config.checkpoint.resume_from:
                load_adapter(peft_model, config.checkpoint.resume_from)
            trainable_parameters = audit.trainable_parameters
            trainable_dtype = audit.trainable_dtype
            audit_dict = audit.as_dict()
            audit_text = audit.format(verbose=config.runtime.verbose_lora_audit)
        _seed_everything(config.training.seed, context.rank)
        if context.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            (
                output_dir / ("finetune_audit.json" if config.full_finetune else "lora_audit.json")
            ).write_text(
                json.dumps(audit_dict, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(audit_text, flush=True)

        if dpo:
            assert config.preference is not None
            training_model: Any = PreferenceModel(
                peft_model, config.preference, reference_model=reference_model
            )
        else:
            training_model = build_training_model(peft_model, config.runtime.loss)
        # For FSDP/HSDP, compile before sharding to avoid Dynamo tracing
        # FSDP's fully_shard hooks (HSDP hang). DDP can compile after wrap.
        is_sharded = (
            context.strategy in (context.strategy.HSDP, context.strategy.FSDP)
            if hasattr(context.strategy, "HSDP")
            else str(context.strategy) in ("hsdp", "fsdp")
        )
        # Use string check for robustness
        try:
            strat = str(context.strategy)
            is_sharded = strat in (
                "hsdp",
                "fsdp",
                "DistributedStrategy.HSDP",
                "DistributedStrategy.FSDP",
            )
        except Exception:
            is_sharded = False
        if is_sharded and config.runtime.torch_compile:
            training_model = maybe_compile(
                training_model,
                config,
                expert_parallel_size=context.expert_parallel_size,
                model_kernels=runtime.model_kernels,
            )
            model = wrap_model(
                training_model, context, spec, config.distributed, master_dtype=master_dtype
            )
        else:
            model = wrap_model(
                training_model, context, spec, config.distributed, master_dtype=master_dtype
            )
            model = maybe_compile(
                model,
                config,
                expert_parallel_size=context.expert_parallel_size,
                model_kernels=runtime.model_kernels,
            )
        _debug_memory(context, "model wrapped")
        tracking.watch(model)
        optimizer = build_optimizer(
            model, config.optimizer, effective_lr=config.effective_learning_rate()
        )

        dataset = _prepare_dataset(config, runtime.tokenizer, context)
        loader, sampler = _make_loader(config, runtime.tokenizer, dataset, context)
        total_steps = _total_steps(config, loader)
        if benchmark:
            total_steps = config.training.benchmark_warmup_steps + config.training.benchmark_steps
        scheduler = build_scheduler(optimizer, config.scheduler, total_steps)

        position = TrainPosition()
        if config.checkpoint.resume_from and config.full_finetune:
            load_full_model_state(model, config.checkpoint.resume_from, context)
        if config.checkpoint.resume_from:
            restored = load_training_state(
                checkpoint=config.checkpoint.resume_from,
                optimizer=optimizer,
                scheduler=scheduler,
                context=context,
            )
            position = TrainPosition(**restored)

        metadata = {
            "model": spec.repo_id,
            "revision": runtime.revision,
            "backend": runtime.backend.value,
            "attention": runtime.attention,
            "model_kernels": runtime.model_kernels,
            "loss_implementation": training_model.loss_implementation,
            "strategy": context.strategy.value,
            "world_size": context.world_size,
            "shard_size": context.shard_size,
            "replicate_size": context.replicate_size,
            "optimizer": config.optimizer.name.value,
            "finetune": "full" if config.full_finetune else "lora",
            "lora_dtype": str(trainable_dtype),
            "lora_trainable_parameters": trainable_parameters,
        }
        if context.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            config.with_model_revision(runtime.revision).write_resolved(
                output_dir / "resolved_config.json"
            )
            logger.info("run_start %s", json.dumps(metadata, sort_keys=True))
            events.emit("run_start", metadata=metadata)
            print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)
        context.barrier()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        if context.device.type == "cuda":
            # Transformers loads a full checkpoint before FSDP2 replaces
            # parameters with local DTensor shards. Release that transient
            # allocator cache before measuring and before long-sequence work.
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(context.device)

        measured_tokens = 0
        measured_time = 0.0
        measured_rates: list[float] = []
        last_metric: dict[str, Any] = {}
        pending_metrics: list[PendingStepMetric] = []
        train_started = time.perf_counter()
        epoch = position.epoch
        while position.step < total_steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            iterator = iter(loader)
            for _ in range(position.batch_in_epoch):
                try:
                    next(iterator)
                except StopIteration:
                    break

            while position.step < total_steps:
                data_started = time.perf_counter()
                batches = _next_group(iterator, config.training.gradient_accumulation_steps)
                if not batches:
                    break
                data_seconds = time.perf_counter() - data_started
                position.batch_in_epoch += len(batches)

                # Loss normalization unit: supervised tokens (CPT/SFT) or pairs (DPO).
                count_units = count_pairs if dpo else count_loss_tokens
                local_tokens = sum(int(count_units(batch).item()) for batch in batches)
                tokens = torch.tensor(
                    float(local_tokens), device=context.device, dtype=torch.float32
                )
                context.reduce_data_parallel(tokens)
                if position.step == 0 and float(tokens.item()) <= 0:
                    raise ValueError("an optimizer step contains no trainable labels")
                # DDP/HSDP averages across replicas, so each replica divides by
                # the mean token count to produce the exact global token mean.
                denominator = tokens / context.data_parallel_size

                step_started = time.perf_counter()
                start_event = None
                end_event = None
                if context.device.type == "cuda":
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                local_loss_sum = torch.zeros((), device=context.device, dtype=torch.float32)
                local_preference_sums = (
                    torch.zeros(len(STAT_NAMES), device=context.device, dtype=torch.float32)
                    if dpo
                    else None
                )
                for micro_index, cpu_batch in enumerate(batches):
                    batch = _move_batch(cpu_batch, context.device)
                    # Full fine-tuning under FSDP/HSDP reduce-scatters every
                    # microbatch: skipping the sync keeps an unsharded fp32
                    # gradient for the whole model (~55 GB for 13B). Gradients
                    # are linear, so accumulating the sharded ones is identical.
                    sync = micro_index == len(batches) - 1 or (config.full_finetune and is_sharded)
                    with maybe_no_sync(model, synchronize=sync):
                        with torch.autocast(
                            device_type=context.device.type,
                            dtype=torch.bfloat16,
                            enabled=context.device.type == "cuda",
                        ):
                            if config.runtime.torch_compile and context.device.type == "cuda":
                                try:
                                    torch.compiler.cudagraph_mark_step_begin()
                                except Exception:
                                    pass
                            output = model(
                                **batch,
                                use_cache=False,
                                num_items_in_batch=denominator,
                            )
                        if output.loss is None:
                            raise RuntimeError("model did not return a training loss")
                        output.loss.backward()
                        if local_preference_sums is not None:
                            stats = training_model.last_stats
                            local_preference_sums.add_(stats)
                            local_loss_sum.add_(stats[0])  # fp32 per-pair loss sum
                        else:
                            local_loss_sum.add_(output.loss.detach().float() * denominator)

                context.sync_replicated_gradients()
                if not config.full_finetune:
                    consolidate_tied_lora_gradients(model)
                grad_norm: torch.Tensor | float | None = None
                if config.training.max_grad_norm > 0:
                    grad_norm = context.clip_grad_norm(
                        model.parameters(),
                        config.training.max_grad_norm,
                    )
                _debug_memory(context, f"step {position.step + 1} before optimizer.step")
                optimizer.step()
                _debug_memory(context, f"step {position.step + 1} after optimizer.step")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if end_event is not None:
                    end_event.record()
                cpu_seconds = time.perf_counter() - step_started
                position.step += 1

                context.reduce_data_parallel(local_loss_sum)
                if local_preference_sums is not None:
                    context.reduce_data_parallel(local_preference_sums)
                warmup = benchmark and (position.step <= config.training.benchmark_warmup_steps)
                pending_metrics.append(
                    PendingStepMetric(
                        step=position.step,
                        global_tokens=tokens,
                        global_loss_sum=local_loss_sum,
                        grad_norm=grad_norm,
                        data_seconds=data_seconds,
                        warmup=warmup,
                        learning_rate=scheduler.get_last_lr()[0],
                        started_at=train_started,
                        cpu_seconds=cpu_seconds,
                        start_event=start_event,
                        end_event=end_event,
                        preference_sums=local_preference_sums,
                    )
                )
                save_every = config.checkpoint.save_every_steps
                should_log = (
                    position.step % config.training.log_every_steps == 0
                    or position.step == 1
                    or position.step == total_steps
                )
                should_flush = (
                    (not benchmark and should_log)
                    # Periodically resolve CUDA events during long stability
                    # benchmarks. Keeping one event pair per step until the
                    # final report would grow host/driver state without bound.
                    or (benchmark and should_log)
                    or (not benchmark and save_every and position.step % save_every == 0)
                )
                if should_flush:
                    for pending in pending_metrics:
                        resolved = pending.resolve(context.device)
                        if not pending.warmup:
                            measured_tokens += resolved["tokens"]
                            measured_time += resolved["step_seconds"]
                            measured_rates.append(resolved["tokens_per_second"])
                        last_metric = resolved
                        if context.is_main and (not benchmark or pending.step == total_steps):
                            _write_metric(
                                output_dir,
                                resolved,
                                write_jsonl=config.logging.metrics_jsonl,
                            )
                            if config.logging.console:
                                print(json.dumps(resolved, sort_keys=True), flush=True)
                            logger.info(
                                "step=%s loss=%.6f lr=%.2e grad_norm=%s tokens/s=%.1f",
                                resolved["step"],
                                resolved["loss"],
                                resolved["learning_rate"],
                                resolved["grad_norm"],
                                resolved["tokens_per_second"],
                            )
                            events.emit("step", **resolved)
                            tracking.log_step(resolved["step"], resolved)
                    pending_metrics.clear()
                if not benchmark and save_every and position.step % save_every == 0:
                    checkpoint_started = time.perf_counter()
                    save_checkpoint(
                        model=model,
                        tokenizer=runtime.tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        config=config,
                        context=context,
                        step=position.step,
                        epoch=epoch,
                        batch_in_epoch=position.batch_in_epoch,
                        metadata=metadata,
                    )
                    last_metric["checkpoint_seconds"] = time.perf_counter() - checkpoint_started
                    if context.is_main:
                        events.emit("checkpoint_saved", step=position.step)
                        logger.info("checkpoint_saved step=%s", position.step)

            epoch += 1
            position.epoch = epoch
            position.batch_in_epoch = 0
            if not config.training.max_steps and epoch >= config.training.num_epochs:
                break

        summary = {
            **metadata,
            "steps": position.step,
            "measured_tokens": measured_tokens,
            "measured_seconds": measured_time,
            "median_equivalent_tokens_per_second": (
                statistics.median(measured_rates) if measured_rates else math.nan
            ),
            "aggregate_tokens_per_second": (
                measured_tokens / measured_time if measured_time else math.nan
            ),
            "peak_memory_gib": (
                torch.cuda.max_memory_reserved(context.device) / 2**30
                if context.device.type == "cuda"
                else 0.0
            ),
            "peak_allocated_memory_gib": (
                torch.cuda.max_memory_allocated(context.device) / 2**30
                if context.device.type == "cuda"
                else 0.0
            ),
            "last_loss": last_metric.get("loss"),
        }
        if not benchmark and config.checkpoint.save_final:
            save_final_weights(
                model,
                runtime.tokenizer,
                output_dir / "final",
                config,
                context,
                {**metadata, "step": position.step},
            )
        if context.is_main:
            (output_dir / ("benchmark.json" if benchmark else "summary.json")).write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            events.emit("run_end", summary=summary)
            logger.info("run_end %s", json.dumps(summary, sort_keys=True))
            tracking.finish(summary)
        context.barrier()
        return summary
    finally:
        tracking.finish()
        # sys.exc_info() is set here only while an exception is propagating.
        context.close(failed=sys.exc_info()[0] is not None)
