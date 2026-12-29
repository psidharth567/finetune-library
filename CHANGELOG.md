# Changelog

## Unreleased

### Added
- `examples/cpu_demo.py`, which runs packing and DPO on a tiny model without a GPU.
- `SHARED_DIR` in `scripts/run.sh`, to mount a folder at the same path in the container.

- Models: Qwen3 0.6B, 1.7B and 4B, Llama 3.2 1B and 3B, and Llama 3.1 8B.
- `configs/examples/qwen3-0.6b-sft.yaml`, for one consumer GPU.

### Changed
- The package imports, and its trainer tests run, without Triton.
- `FINETUNE_WEIGHTS_DIR` replaces `TOOLKIT_WEIGHTS`. The old name still works.
- Configuration errors print one line. `FINETUNE_DEBUG=1` shows the traceback.
- `scripts/run.sh` no longer mounts `/projects` automatically. Set `SHARED_DIR=/projects` instead.

### Fixed
- `merge` applied the embedding adapter twice for models that share the embedding and LM head, such as
  Gemma 4. Merge those adapters again. The adapters themselves are correct.
- The container starts on GeForce cards and on drivers 570 and newer, which can't use the CUDA
  compatibility libraries in the image.
- `scripts/run.sh` uses your config file and `data/` folder. It used to see only those built into the image.

## 1.4.0

- Full fine-tuning (`lora: null`) for all tasks, and multi-node training.

## 1.3.0

- Configs for the OLMo 2 and 3 base models.

Earlier versions are described in the commit history.
