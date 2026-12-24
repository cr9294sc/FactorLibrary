import json
import os
import re
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import polars as pl
import pytest
from factorlib import core
from factorlib.core import errors, io
from factorlib.core.runs import RunTracker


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

    with pytest.raises(OSError, match=rf"^{stage}$") as exc:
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

    def stage_second_version() -> None:
        with core.stage_versioned_dir(manifest, required_files=files) as second:
            core.write_text_atomic(second / "a", "new")
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "replace":
                core.write_text_atomic(second / "b", "new")
                monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(expected[failure]):
        stage_second_version()

    assert manifest.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {first, manifest}
    assert all((first / name).read_bytes() == b"old" for name in files)

    if failure == "replace":
        monkeypatch.undo()
    with core.stage_versioned_dir(manifest, required_files=files) as recovered:
        for name in files:
            core.write_text_atomic(recovered / name, "recovered")
    assert json.loads(manifest.read_bytes()) == {"version": recovered.name, "files": files}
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
    with (
        pytest.raises(KeyboardInterrupt),
        core.stage_versioned_dir(manifest, required_files=["a"]) as version,
    ):
        core.write_text_atomic(version / "a", "complete")

    current = json.loads(manifest.read_bytes())
    assert (tmp_path / current["version"] / "a").read_bytes() == b"complete"


@pytest.mark.parametrize("names", [[], ["../outside"], ["/outside"], "file"])
def test_invalid_manifest_entries(tmp_path: Path, names: list[str] | str) -> None:
    message = (
        "产物路径必须在版本目录内"
        if isinstance(names, list) and names
        else "required_files 必须是非空的相对文件名序列"
    )
    with (
        pytest.raises(ValueError, match=message),
        core.stage_versioned_dir(tmp_path / "latest.json", required_files=names),
    ):
        pytest.fail("invalid artifact names must be rejected before staging")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("compressed", [True, False])
def test_npz_round_trip(tmp_path: Path, compressed: bool) -> None:
    path = tmp_path / "checkpoint"
    for value in (1, 2):
        scores = np.full(128, value)
        core.write_npz_atomic(path, compressed=compressed, scores=scores)
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["scores"], scores)
        with ZipFile(path) as zipped:
            assert zipped.getinfo("scores.npy").compress_type == (
                ZIP_DEFLATED if compressed else ZIP_STORED
            )
        assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("compressed", [True, False])
@pytest.mark.parametrize("stage", ["interrupt", "write", "replace"])
def test_npz_failure_preserves_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compressed: bool, stage: str
) -> None:
    path = tmp_path / "checkpoint.npz"
    core.write_npz_atomic(path, compressed=compressed, scores=np.arange(3))
    previous = path.read_bytes()
    failure = KeyboardInterrupt() if stage == "interrupt" else OSError(stage)

    def fail_write(stream: BinaryIO, **arrays: object) -> None:
        stream.write(b"partial")
        raise failure

    def fail_replace(src: str, dst: Path) -> None:
        assert dst == path
        raise failure

    with monkeypatch.context() as patch:
        if stage == "replace":
            patch.setattr(os, "replace", fail_replace)
        else:
            patch.setattr(np, "savez_compressed" if compressed else "savez", fail_write)
        with pytest.raises(type(failure)) as caught:
            core.write_npz_atomic(path, compressed=compressed, scores=np.arange(4))
    assert caught.value is failure
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("suffix", ["json", "npz"])
def test_concurrent_snapshot_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    path = tmp_path / f"snapshot.{suffix}"
    ready = Barrier(3, timeout=10)
    release = Barrier(3, timeout=10)
    replace = os.replace

    def publish(version: int) -> None:
        values = np.full(4096, version)
        if suffix == "json":
            core.write_json_atomic(path, {"version": version, "values": values.tolist()})
        else:
            core.write_npz_atomic(path, version=version, values=values)

    def read() -> int:
        if suffix == "json":
            snapshot = json.loads(path.read_bytes())
            version = snapshot["version"]
            assert snapshot["values"] == [version] * 4096
        else:
            with np.load(path, allow_pickle=False) as archive:
                version = archive["version"].item()
                np.testing.assert_array_equal(archive["values"], np.full(4096, version))
        return version

    def synchronized_replace(src: str, dst: Path) -> None:
        ready.wait()
        release.wait()
        replace(src, dst)

    publish(0)
    monkeypatch.setattr(os, "replace", synchronized_replace)
    previous = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for first in range(1, 16, 2):
            versions = (first, first + 1)
            writers = [pool.submit(publish, version) for version in versions]
            ready.wait()
            assert read() == previous
            release.wait()
            for _ in range(3):
                assert read() in (previous, *versions)
            for writer in writers:
                writer.result()
            previous = read()
            assert previous in versions
    assert list(tmp_path.iterdir()) == [path]


def test_tracker_snapshot_recovery_preserves_generation_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = RunTracker(runs_root=tmp_path)
    directory = tracker.run_dir
    meta = directory / "run_meta.json"
    heartbeat = directory / "heartbeat.json"
    log = directory / "generations.jsonl"
    first = {"generation": 1}
    second = {"generation": 2}
    tracker.log_generation(first)
    prefix = log.read_bytes()
    tracker.update_heartbeat(first)
    extra = tracker.save_json("meta.json", first)
    previous = {path: path.read_bytes() for path in (meta, heartbeat, extra)}

    def fail_replace(src: str, dst: Path) -> None:
        assert dst in previous
        raise OSError("snapshot failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="snapshot failed"):
            tracker.update_heartbeat(second)
        with pytest.raises(OSError, match="snapshot failed"):
            tracker.save_json("meta.json", second)
        with pytest.raises(OSError, match="snapshot failed"):
            tracker.finish(n_evaluated=2)
        tracker.log_generation(second)
    assert set(directory.iterdir()) == {*previous, log}
    for path, content in previous.items():
        assert path.read_bytes() == content
        path.write_bytes(b'{"truncated":')

    tracker.update_heartbeat(second)
    tracker.save_json("meta.json", second)
    tracker.finish(n_evaluated=2)
    final = json.loads(meta.read_bytes())
    assert final["status"] == "completed"
    assert final["n_evaluated"] == 2
    assert json.loads(heartbeat.read_bytes())["progress"] == second
    assert json.loads(extra.read_bytes()) == second
    records = log.read_bytes()
    assert records.startswith(prefix)
    assert records.endswith(b"\n")
    assert [json.loads(line) for line in records.splitlines()] == [first, second]


def test_no_ble001_exemptions_in_package() -> None:
    package = Path(__file__).resolve().parents[2] / "python" / "factorlib"
    pattern = re.compile(r"#\s*noqa\s*:[^\n#]*\bBLE001\b", re.IGNORECASE)
    sources = list(package.rglob("*.py"))
    assert sources
    assert not [path for path in sources if pattern.search(path.read_text(encoding="utf-8"))]
