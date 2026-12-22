"""探针 3/4 的信号生成：按日分块法方程 Ridge（GPU），严格时序切分。

切分：train 2017-01~2021-12（尾部 purge 2 日）；λ 在 2022 上按 RankIC 选；
最终以 train+val（尾部 purge 2 日）重拟合，仅输出 2023-01~2024-12 的 OOS 预测。
目标：逐日截面 rank-gauss 的标签。特征缺失填 0。预测**不**按标签有效性掩码（标签 NaN 编码了
t+1 可交易性，属前视信息），仅按特征覆盖率掩码。
输出：data/derived/probes/ridge_signal.parquet（T_close 宽表，索引 YYYYMMDD，列 sym6）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, F, load_axes, load_cube, load_label  # noqa: E402
from probe1_selection_bias import _mpearson, _rank  # noqa: E402

dev = torch.device("cuda")
PURGE = 2


def rank_gauss_label(lab: np.ndarray) -> np.ndarray:
    out = np.full_like(lab, np.nan)
    for t in range(lab.shape[0]):
        v = lab[t]
        m = np.isfinite(v)
        n = int(m.sum())
        if n < 30:
            continue
        r = v[m].argsort().argsort().astype(np.float64)
        out[t, m] = ndtri((r + 0.5) / n).astype(np.float32)
    return out


def gram(cube, y, rows: np.ndarray, step: int = 20) -> tuple[torch.Tensor, torch.Tensor, int]:
    G = torch.zeros(F, F, dtype=torch.float64, device=dev)
    b = torch.zeros(F, dtype=torch.float64, device=dev)
    n = 0
    for i in range(0, len(rows), step):
        r = rows[i : i + step]
        x = torch.from_numpy(np.ascontiguousarray(cube[:, r[0] : r[-1] + 1, :])).to(dev)
        yy = torch.from_numpy(y[r[0] : r[-1] + 1]).to(dev)
        m = torch.isfinite(yy)
        x = torch.nan_to_num(x)  # (F,d,N)
        x = x * m[None]
        xf = x.reshape(F, -1).double()
        yf = torch.nan_to_num(yy).reshape(-1).double() * m.reshape(-1)
        G += xf @ xf.T
        b += xf @ yf
        n += int(m.sum())
    return G, b, n


def predict(cube, w: torch.Tensor, rows: np.ndarray, step: int = 20) -> np.ndarray:
    out = np.full((len(rows), cube.shape[2]), np.nan, np.float32)
    wf = w.float()
    for i in range(0, len(rows), step):
        r = rows[i : i + step]
        x = torch.from_numpy(np.ascontiguousarray(cube[:, r[0] : r[-1] + 1, :])).to(dev)
        cov = torch.isfinite(x).float().mean(0)  # (d,N)
        p = torch.einsum("f,fdn->dn", wf, torch.nan_to_num(x))
        p = torch.where(cov >= 0.5, p, torch.full_like(p, float("nan")))
        out[i : i + len(r)] = p.cpu().numpy()
    return out


def rank_ic(pred: np.ndarray, lab: np.ndarray) -> np.ndarray:
    p = torch.from_numpy(pred).to(dev)
    y = torch.from_numpy(lab).to(dev)
    m = torch.isfinite(p) & torch.isfinite(y)
    return _mpearson(_rank(torch.nan_to_num(p), m), _rank(torch.nan_to_num(y), m), m).cpu().numpy()


def main() -> None:
    dates, stocks = load_axes()
    yr = dates // 10000
    cube, lab = load_cube(), load_label()
    y = rank_gauss_label(lab)
    tr_end = int(np.where(yr <= 2021)[0][-1]) + 1
    va = np.where(yr == 2022)[0]
    te = np.where(yr >= 2023)[0]
    tr = np.arange(0, tr_end - PURGE)

    G, b, n = gram(cube, y, tr)
    print(f"train rows={n:,}")
    best, best_ic = None, -1.0
    eye = torch.eye(F, dtype=torch.float64, device=dev)
    for lam in (1e4, 1e5, 1e6, 1e7, 3e7, 1e8, 3e8, 1e9):
        w = torch.linalg.solve(G + lam * eye, b)
        ic = np.nanmean(rank_ic(predict(cube, w, va), lab[va]))
        print(f"lambda={lam:g} val RankIC={ic:.4f}")
        if ic > best_ic:
            best, best_ic = lam, ic
    print(f"best lambda={best:g}")

    full = np.arange(0, int(va[-1]) + 1 - PURGE)
    G, b, n = gram(cube, y, full)
    w = torch.linalg.solve(G + best * eye, b)
    pred = predict(cube, w, te)
    ic = rank_ic(pred, lab[te])
    print(f"TEST RankIC mean={np.nanmean(ic):.4f} ICIR={np.nanmean(ic) / np.nanstd(ic):.3f}")
    df = pl.DataFrame(
        {str(s): pred[:, j].astype(np.float64) for j, s in enumerate(stocks)}
    ).with_columns(pl.Series("__index_level_0__", dates[te].astype(np.int64)))
    df = df.select(["__index_level_0__", *[c for c in df.columns if c != "__index_level_0__"]])
    out = OUT / "ridge_signal.parquet"
    df.write_parquet(out)
    np.save(OUT / "ridge_w.npy", w.cpu().numpy())
    print("saved", out, df.shape)


if __name__ == "__main__":
    main()
