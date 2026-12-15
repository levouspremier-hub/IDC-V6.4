"""M7.1 运行产物 writer。

任一 smoke/eval 输出完整 §1.4 文件；Parquet 可由 DuckDB 读取；同 run id 不覆盖已有成功结果；
失败运行也有 manifest 与失败分类。大 checkpoint/raw data 不入 git。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

import pandas as pd
import yaml


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            text=True).strip()
    except Exception:
        return "unknown"


def run_path(run_id: str, base_dir: str | Path = "runs") -> Path:
    """Resolve a single run name before any artifact or checkpoint writes."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", run_id):
        raise ValueError("invalid run id")
    base = Path(base_dir)
    folder = base / run_id
    if folder.is_symlink() or not folder.resolve().is_relative_to(base.resolve()):
        raise ValueError("run directory must remain inside its output root")
    return folder


# M5.4i：writer 自己写入 manifest 的字段。调用方**不得**通过 manifest_metadata
# 覆盖它们 —— 否则账本的可信度就交给调用方了。
RESERVED_MANIFEST_FIELDS = (
    "run_id",
    "revision",
    "dependency_lock_hash",
    "data_hash",
    "scenario_hash",
    "seed",
    "command",
    "status",
    "failure_classification",
)


def write_run(
    run_id: str,
    *,
    config: dict,
    metrics: pd.DataFrame,
    report: dict,
    base_dir: str = "runs",
    seed: int = 0,
    command: str = "",
    data_hash: str | None = None,
    scenario_hash: str | None = None,
    dependency_lock_hash: str | None = None,
    status: str = "success",
    failure_classification: str | None = None,
    manifest_metadata: dict | None = None,
) -> Path:
    """写一个标准 run。`manifest_metadata` 是**受控**扩展：只能新增字段。

    不得覆盖 `RESERVED_MANIFEST_FIELDS`；冲突时**明确失败**而不是静默改写。
    """
    run_dir = run_path(run_id, base_dir)
    metadata = dict(manifest_metadata or {})
    clashes = sorted(set(metadata) & set(RESERVED_MANIFEST_FIELDS))
    if clashes:
        raise ValueError(
            f"manifest_metadata 不得覆盖 writer 保留字段：{clashes}"
        )

    manifest_path = run_dir / "manifest.json"

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # 已有**成功**结果不得被**任何**后续状态覆盖（含 status="failed"）。
        # 仅拦 success→success 会让一次失败的复跑销毁此前的成功产物（M5.4c 修复）。
        if existing.get("status") == "success":
            raise FileExistsError(
                f"run {run_id} 已存在成功结果，不得被 status={status!r} 覆盖"
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    metrics.to_parquet(run_dir / "metrics.parquet")
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "revision": git_revision(),
        "dependency_lock_hash": dependency_lock_hash,
        "data_hash": data_hash,
        "scenario_hash": scenario_hash,
        "seed": seed,
        "command": command,
        "status": status,
        "failure_classification": failure_classification,
    }
    manifest.update(metadata)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir


def finalize_run(run_id, *, receipt_builder, verifier, before_commit=None, writer=None, **kwargs):
    """Publish verified small artifacts, then atomically commit the success manifest.

    Callbacks resolve staged metadata via overrides and large immutable files via
    the live folder. No checkpoint or episode directory is copied. Until the last
    replace the live manifest remains non-success, so failure handling can run.
    """
    base = Path(kwargs.get('base_dir', 'runs'))
    folder = run_path(run_id, base)
    manifest = folder / 'manifest.json'
    if json.loads(manifest.read_text()).get('status') == 'success':
        raise FileExistsError('successful run cannot be finalized again')
    stage = Path(tempfile.mkdtemp(prefix=f'.{run_id}-finalize-', dir=base))
    pending = stage.with_name(stage.name + '.manifest.tmp')
    committed = False
    try:
        options = {**kwargs, 'base_dir': str(stage), 'status': 'success'}
        staged = (write_run if writer is None else writer)(run_id, **options)
        names = ('config.yaml', 'metrics.parquet', 'report.json', 'manifest.json')
        overrides = {name: staged / name for name in names}
        receipt = staged / 'artifact_verification.json'
        receipt.write_text(json.dumps(receipt_builder(folder, overrides), indent=2) + '\n')
        for path in [*overrides.values(), receipt]:
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        os.replace(staged / 'manifest.json', pending)
        for name in (*names[:3], 'artifact_verification.json'):
            os.replace(staged / name, folder / name)
        shutil.rmtree(stage)
        verifier(folder, {'manifest.json': pending})
        if before_commit is not None:
            before_commit()
        # There must be no fallible work after publishing success.
        os.replace(pending, manifest)
        committed = True
        return folder
    finally:
        if not committed:
            # Keep the original finalization error, even if cleanup also fails.
            with suppress(OSError):
                shutil.rmtree(stage)
            with suppress(OSError):
                pending.unlink(missing_ok=True)
