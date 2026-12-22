"""anon400 探针公共工具：float32 因子立方体构建与只读加载（不触碰核心包）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "QuantENV/final_project/project_data"
OUT = ROOT / "data/derived/probes"
T, N, F = 1943, 5642, 400
CUBE = OUT / "anon400_f32.npy"  # (F, T, N) float32
LABEL = OUT / "label_f32.npy"  # (T, N) float32
AXES = OUT / "axes.npz"


def _read_col(path: Path, col: str) -> np.ndarray:
    df = pl.read_parquet(path, columns=[col])
    v = df[col].cast(pl.Float32).to_numpy()
    v = np.where(np.isfinite(v), v, np.nan).astype(np.float32)
    return v.reshape(T, N)


def build_cube() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if CUBE.exists() and LABEL.exists() and AXES.exists():
        return
    head = pl.read_parquet(SRC / "label/label.parquet", columns=["date", "stock"])
    dates = head["date"].to_numpy().reshape(T, N)[:, 0]
    stocks = head["stock"].to_numpy().reshape(T, N)[0]
    assert (head["date"].to_numpy().reshape(T, N) == dates[:, None]).all()
    np.savez(AXES, dates=dates, stocks=stocks)
    np.save(LABEL, _read_col(SRC / "label/label.parquet", "label"))
    mm = np.lib.format.open_memmap(CUBE, mode="w+", dtype=np.float32, shape=(F, T, N))

    def work(i: int) -> None:
        name = f"factor{i + 1:03d}"
        mm[i] = _read_col(SRC / f"train/{name}.parquet", name)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, range(F)))
    mm.flush()


def load_axes() -> tuple[np.ndarray, np.ndarray]:
    z = np.load(AXES, allow_pickle=True)
    return z["dates"], z["stocks"]


def load_cube() -> np.ndarray:
    return np.load(CUBE, mmap_mode="r")


def load_label() -> np.ndarray:
    return np.load(LABEL)


if __name__ == "__main__":
    build_cube()
    print("ok", CUBE, CUBE.stat().st_size / 1e9, "GB")
