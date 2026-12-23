"""整文件快照的原子发布。追加式 JSONL 和 SQLite 仍使用各自的追加与事务接口。"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

import polars as pl

__all__ = [
    "write_text_atomic",
    "write_json_atomic",
    "write_csv_atomic",
    "write_parquet_atomic",
    "stage_versioned_dir",
]


def write_text_atomic(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """以指定编码原子替换文本文件。"""
    with _atomic_file(Path(path)) as stream:
        stream.write(text.encode(encoding))


def write_json_atomic(path: str | Path, data: object) -> None:
    """写入 UTF-8 JSON，拒绝非标准的 NaN 和无穷值。"""
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False))


def write_csv_atomic(path: str | Path, frame: pl.DataFrame) -> None:
    """写入带表头的单个 CSV 文件。"""
    with _atomic_file(Path(path)) as stream:
        frame.write_csv(stream)


def write_parquet_atomic(path: str | Path, frame: pl.DataFrame) -> None:
    """使用 Polars 默认的 Zstandard 压缩写入单个 Parquet 文件。"""
    with _atomic_file(Path(path)) as stream:
        frame.write_parquet(stream)


@contextmanager
def _atomic_file(target: Path) -> Iterator[BinaryIO]:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        # 清理失败时仍向调用方报告最初的写入错误。
        with suppress(OSError):
            os.unlink(temporary)
        raise
    _sync_directory(target.parent)


def _sync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    # 部分文件系统不支持目录 fsync，此时文件已完成替换。
    with suppress(OSError):
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def stage_versioned_dir(
    manifest_path: str | Path, *, required_files: Sequence[str]
) -> Iterator[Path]:
    """在清单旁创建独立版本目录，正常退出且所列文件齐备时发布。

    调用方在上下文内写完、关闭并校验产物。读者只读取一次清单，按清单所在目录
    下的 version 和 files 相对路径访问该版本。已发布目录应保持不变，旧版保留。
    """
    manifest = Path(manifest_path)
    if isinstance(required_files, str) or not required_files:
        raise ValueError("required_files 必须是非空的相对文件名序列")
    files = [Path(name) for name in required_files]
    if any(path.is_absolute() or ".." in path.parts or not path.name for path in files):
        raise ValueError("产物路径必须在版本目录内")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    version = Path(tempfile.mkdtemp(dir=manifest.parent, prefix="version-"))
    publishing = False
    try:
        yield version
        root = version.resolve()
        for path in files:
            artifact = version / path
            if not artifact.is_file() or not artifact.resolve().is_relative_to(root):
                raise ValueError(f"版本目录中缺少有效产物 {path}")
        _sync_directory(version)
        _sync_directory(manifest.parent)
        publishing = True
        write_json_atomic(
            manifest, {"version": version.name, "files": [p.as_posix() for p in files]}
        )
    except BaseException:
        # 中断可能发生在 replace 成功之后，不能删除清单已引用的版本。
        if not publishing or _can_discard_version(manifest, version):
            shutil.rmtree(version, ignore_errors=True)
        raise


def _can_discard_version(manifest: Path, version: Path) -> bool:
    try:
        current = json.loads(manifest.read_bytes())
    except (FileNotFoundError, ValueError):
        return True
    except OSError:
        # 无法确认发布状态时保留产物。
        return False
    return not isinstance(current, dict) or current.get("version") != version.name
