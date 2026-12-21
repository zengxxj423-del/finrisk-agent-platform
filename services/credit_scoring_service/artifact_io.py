"""资产 A 模型产物路径解析与 SHA-256 完整性校验公共工具模块。"""

from __future__ import annotations

import hashlib
from pathlib import Path

HASH_CHUNK_SIZE_BYTES = 65536  # 流式计算文件哈希的分块大小（64 KB）
METADATA_FILENAME = "model_metadata.json"  # 模型元数据标准文件名


def compute_file_sha256(path: Path) -> str:
    """
    功能说明：以固定分块流式计算指定文件的 SHA-256 十六进制摘要，
    供离线导出与在线验签共用，确保校验口径一致。

    参数：
        path (Path): 待计算摘要的文件路径。

    返回：
        str: 小写 64 位 SHA-256 十六进制字符串。

    异常：
        FileNotFoundError: 文件不存在时抛出。
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK_SIZE_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_artifacts_dir(
    base_dir: Path,
    model_version: str | None = None,
) -> Path:
    """
    功能说明：解析包含 model_metadata.json 的实际模型产物目录。
    优先检查 base_dir 根目录；若不存在且指定了 model_version，则向下寻址
    base_dir / model_version 子目录，兼容单目录测试与多版本生产归档布局。

    参数：
        base_dir (Path): 模型产物基础目录路径。
        model_version (str | None): 可选的语义版本号子目录名（如 "v0.1.0"）。

    返回：
        Path: 包含 model_metadata.json 的具体目录路径。

    异常：
        FileNotFoundError: 根目录与版本子目录均未找到模型元数据时抛出。
    """
    if (base_dir / METADATA_FILENAME).exists():
        return base_dir

    if model_version:
        versioned_dir = base_dir / model_version
        if (versioned_dir / METADATA_FILENAME).exists():
            return versioned_dir

    searched = (
        f"{base_dir} 或 {base_dir / model_version}" if model_version else str(base_dir)
    )
    raise FileNotFoundError(
        f"未在 {searched} 找到 {METADATA_FILENAME}，"
        "请先运行 training/train_lgbm.py 生成可复现产物"
    )
