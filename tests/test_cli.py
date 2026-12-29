"""Command line errors, scripts/run.sh, and the README example (CPU only)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from finetune_library.cli import main
from finetune_library.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "configs/examples/qwen3-8b-dpo.yaml"


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("FINETUNE_DEBUG", raising=False)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("task: dpo", "taks: dpo", "taks"),
        ("data/dummy_dpo.jsonl", "data/typo.jsonl", "data.path does not exist"),
        ("task: dpo", "task: [", "while parsing"),
    ],
)
def test_config_mistakes_give_a_readable_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], old: str, new: str, message: str
) -> None:
    text = (ROOT / EXAMPLE).read_text()
    assert old in text
    path = tmp_path / "config.yaml"
    path.write_text(text.replace(old, new))
    with pytest.raises(SystemExit) as exit_info:
        main(["prepare-data", "--config", str(path)])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2
    assert err.startswith("error in ") and message in err


def test_readme_config_is_valid() -> None:
    blocks = re.findall(r"```yaml\n(.*?)```", (ROOT / "README.md").read_text(), re.S)
    assert blocks
    for block in blocks:
        ExperimentConfig.model_validate(yaml.safe_load(block))


def _run(
    tmp_path: Path, *args: str, driver: str = "x86_64 Kernel Module  535.288.01"
) -> subprocess.CompletedProcess[str]:
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "docker").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    (fake / "docker").chmod(0o755)
    (tmp_path / "nvidia").write_text(f"NVRM version: NVIDIA UNIX {driver}  Release\n")
    env = {k: v for k, v in os.environ.items() if k not in {"NODE", "DEV", "GPUS", "NNODES"}}
    env.update(
        PATH=f"{fake}:{os.environ['PATH']}",
        HF_HOME=str(tmp_path / "hf"),
        LOG=str(tmp_path / "run.log"),
        NVIDIA_VERSION_FILE=str(tmp_path / "nvidia"),
    )
    return subprocess.run(["scripts/run.sh", *args], env=env, capture_output=True, text=True)


def test_run_script_uses_the_callers_config_and_data(tmp_path: Path) -> None:
    config = tmp_path / "mine.yaml"  # outside the repo
    config.write_text((ROOT / EXAMPLE).read_text())
    result = _run(tmp_path, str(config), "train")
    assert result.returncode == 0, result.stderr
    assert f"{config}:/run-config/mine.yaml:ro" in result.stdout
    assert f"{ROOT}/data:/opt/toolkit/finetune-library/data:ro" in result.stdout
    assert "launch-one-node.sh /run-config/mine.yaml train" in result.stdout


def test_run_script_rejects_a_missing_config_but_merge_needs_none(tmp_path: Path) -> None:
    result = _run(tmp_path, "nope.yaml", "train")
    assert result.returncode == 2 and "config not found" in result.stderr
    (tmp_path / "bin/docker").unlink()
    (tmp_path / "bin").rmdir()
    result = _run(tmp_path, "_", "merge", "--checkpoint", "a", "--output", "b")
    assert result.returncode == 0
    assert "finetune-lib merge --checkpoint a --output b" in result.stdout


@pytest.mark.parametrize(
    ("driver", "native"),
    [
        ("x86_64 Kernel Module  535.288.01", False),
        ("x86_64 Kernel Module  580.95.05", True),
        ("Open Kernel Module for x86_64  615.78.08", True),
    ],
)
def test_run_script_drops_compat_libraries_on_new_drivers(
    tmp_path: Path, driver: str, native: bool
) -> None:
    result = _run(tmp_path, EXAMPLE, "train", driver=driver)
    assert result.returncode == 0, result.stderr
    assert ("LD_LIBRARY_PATH=/usr/local/cuda/lib64" in result.stdout) is native
