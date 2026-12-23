import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import BinaryIO

import polars as pl
import pytest
from factorlib import core
from factorlib.core import errors, io


def test_domain_errors_are_exported() -> None:
    assert set(errors.__all__) | set(io.__all__) <= set(core.__all__)
    assert core.FactorLibError is errors.FactorLibError
    assert issubclass(core.FactorLibError, Exception)
    for error in (
        errors.DataAlignmentError,
        errors.LookaheadViolationError,
        errors.SolverError,
        errors.RegistryError,
    ):
        assert getattr(core, error.__name__) is error
        assert issubclass(error, core.FactorLibError)


def test_atomic_writers_create_and_overwrite(tmp_path: Path) -> None:
    text = tmp_path / "notes" / "report.txt"
    metadata = tmp_path / "metadata" / "run.json"
    csv = tmp_path / "csv" / "scores.csv"
    parquet = tmp_path / "parquet" / "scores.parquet"

    for name in ("旧值", "新值,含逗号"):
        record = {"name": name, "score": 42}
        frame = pl.DataFrame([record])
        core.write_text_atomic(text, name)
        core.write_json_atomic(metadata, record)
        core.write_csv_atomic(csv, frame)
        core.write_parquet_atomic(parquet, frame)

        assert text.read_text(encoding="utf-8") == name
        assert json.loads(metadata.read_bytes()) == record
        assert pl.read_csv(csv).equals(frame)
        assert pl.read_parquet(parquet).equals(frame)
        for path in (text, metadata, csv, parquet):
            assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("stage", ["write", "fsync", "replace"])
def test_failed_write_preserves_previous_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    target = tmp_path / "scores.parquet"
    target.write_bytes(b"\x00previous\xff")
    failure = OSError(stage)

    def fail_write(self: pl.DataFrame, file: BinaryIO, **kwargs: object) -> None:
        file.write(b"partial")
        raise failure

    def fail_sync(fd: int) -> None:
        assert os.fstat(fd).st_size > 0
        raise failure

    def fail_replace(src: str | Path, dst: str | Path) -> None:
        assert Path(src).parent == target.parent
        assert Path(src) != target
        assert Path(dst) == target
        raise failure

    if stage == "write":
        monkeypatch.setattr(pl.DataFrame, "write_parquet", fail_write)
    elif stage == "fsync":
        monkeypatch.setattr(os, "fsync", fail_sync)
    else:
        monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError) as exc:
        core.write_parquet_atomic(target, pl.DataFrame({"score": [1]}))
    assert exc.value is failure
    assert target.read_bytes() == b"\x00previous\xff"
    assert list(tmp_path.iterdir()) == [target]


def test_concurrent_writes_publish_only_complete_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "report.txt"
    target.write_bytes(b"previous")
    versions = ("a" * 65536, "b" * 65536)
    ready = Barrier(len(versions), timeout=5)
    replace = os.replace

    def synchronized_replace(src: str | Path, dst: str | Path) -> None:
        assert target.read_bytes() == b"previous"
        ready.wait()
        replace(src, dst)

    def publish(text: str) -> str:
        core.write_text_atomic(target, text)
        return target.read_text(encoding="utf-8")

    monkeypatch.setattr(os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=len(versions)) as pool:
        observed = list(pool.map(publish, versions))
    assert all(content in versions for content in observed)
    assert target.read_text(encoding="utf-8") in versions
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(os.name != "posix", reason="仅 POSIX 同步父目录")
def test_directory_sync_is_best_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "report.csv"
    calls: list[str] = []

    def sync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            calls.append("directory")
            assert target.read_bytes() == b"score\n1\n"
            raise OSError("directory sync unsupported")
        calls.append("file")
        assert not target.exists()
        assert os.fstat(fd).st_size > 0

    monkeypatch.setattr(os, "fsync", sync)
    core.write_csv_atomic(target, pl.DataFrame({"score": [1]}))
    assert calls == ["file", "directory"]


def test_versioned_publish_retains_previous_snapshot(tmp_path: Path) -> None:
    manifest = tmp_path / "reports" / "latest.json"
    files = ["meta.json", "data/scores.csv"]
    with core.stage_versioned_dir(manifest, required_files=files) as first:
        core.write_json_atomic(first / files[0], {"run": 1})
        core.write_csv_atomic(first / files[1], pl.DataFrame({"score": [1]}))
        assert not manifest.exists()

    previous = json.loads(manifest.read_bytes())
    assert previous == {"version": first.name, "files": files}
    with core.stage_versioned_dir(manifest, required_files=files) as second:
        core.write_json_atomic(second / files[0], {"run": 2})
        core.write_csv_atomic(second / files[1], pl.DataFrame({"score": [2]}))
        assert json.loads(manifest.read_bytes()) == previous

    current = json.loads(manifest.read_bytes())
    assert current == {"version": second.name, "files": files}
    assert first != second
    for run, snapshot in enumerate((previous, current), start=1):
        directory = manifest.parent / snapshot["version"]
        assert json.loads((directory / files[0]).read_bytes()) == {"run": run}
        assert pl.read_csv(directory / files[1])["score"].to_list() == [run]


@pytest.mark.parametrize("failure", ["interrupt", "missing", "replace"])
def test_versioned_publish_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    manifest = tmp_path / "latest.json"
    files = ["a", "b"]
    with core.stage_versioned_dir(manifest, required_files=files) as first:
        for name in files:
            core.write_text_atomic(first / name, "old")
    previous = manifest.read_bytes()

    def fail_replace(src: str | Path, dst: str | Path) -> None:
        assert Path(dst) == manifest
        raise OSError("manifest replace failed")

    expected = {"interrupt": KeyboardInterrupt, "missing": ValueError, "replace": OSError}
    with pytest.raises(expected[failure]):
        with core.stage_versioned_dir(manifest, required_files=files) as second:
            core.write_text_atomic(second / "a", "new")
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "replace":
                core.write_text_atomic(second / "b", "new")
                monkeypatch.setattr(os, "replace", fail_replace)

    assert manifest.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {first, manifest}
    assert all((first / name).read_bytes() == b"old" for name in files)


def test_interruption_after_manifest_replace_keeps_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "latest.json"
    replace = os.replace

    def interrupt_after_replace(src: str | Path, dst: str | Path) -> None:
        replace(src, dst)
        if Path(dst) == manifest:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt_after_replace)
    with pytest.raises(KeyboardInterrupt):
        with core.stage_versioned_dir(manifest, required_files=["a"]) as version:
            core.write_text_atomic(version / "a", "complete")

    current = json.loads(manifest.read_bytes())
    assert (tmp_path / current["version"] / "a").read_bytes() == b"complete"


@pytest.mark.parametrize("names", [[], ["../outside"], ["/outside"], "file"])
def test_invalid_manifest_entries(tmp_path: Path, names: list[str] | str) -> None:
    with pytest.raises(ValueError):
        with core.stage_versioned_dir(tmp_path / "latest.json", required_files=names):
            pytest.fail("invalid artifact names must be rejected before staging")
    assert not list(tmp_path.iterdir())
