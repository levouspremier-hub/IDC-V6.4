"""失败快照的数学实现来源指纹（M6.P2C-AZ）。

``planning/model.py`` 的 ``capture_b_failure`` 原先只把 ``model.py`` /
``numeric_contract.py`` 写进快照的 ``source_file_hashes``。AW/AX/AY 把数学实现
拆到 ``certificates.py`` / ``primal_polish.py`` / ``coordinates.py`` 之后，旧两
文件集合无法单独标识**被拆出实现**的后续变化，失败现场的根因定位因此缺来源。

本模块只按**固定同级路径**读取这六个实现文件并计算 SHA256：

- 不导入 ``planning.model`` / ``planning.corrector`` / 任何运行或诊断工具；
- 不扫描整个仓库，**不缓存**源码 hash（每次调用都重新读盘）；
- 文件缺失或不可读时**直接抛出** ``OSError``，绝不填 ``unknown`` / 空 hash。

范围限定：这六个 hash 只标识**本轮拆分相关的数学实现**；输入、依赖与候选来源
仍由快照原有的 ``dependency_lock_sha256`` / ``source_paths`` 等字段绑定。本模块
**不**把 ``complete_provenance`` 扩大为「整个训练来源完整」的保证。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

#: 固定同级路径顺序：本轮拆分相关的六个数学实现文件；basename 即快照键。
FAILURE_SNAPSHOT_SOURCE_FILES = (
    'model.py',
    'numeric_contract.py',
    'certificates.py',
    'primal_polish.py',
    'coordinates.py',
    'failure_provenance.py',
)


def failure_snapshot_source_hashes() -> dict[str, str]:
    """读取六文件并返回 ``{basename: sha256}``；缺失/不可读直接抛 ``OSError``。"""
    directory = Path(__file__).resolve().parent
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in FAILURE_SNAPSHOT_SOURCE_FILES}
