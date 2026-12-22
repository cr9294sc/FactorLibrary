"""探针 5：IC 滞后曲线与 α5d 对 α1d 的独立性（GPU，不触碰核心包）。

(a) 400 单因子在 k=0..10 日滞后标签上的 RankIC 衰减（全样本 2017–24，仅描述性）；
(b) Ridge-1d 样本外信号（2023–24）的滞后曲线；
(c) 训练 Ridge-5d（累计 5 日标签），比较 p1/p5 的截面秩相关、对各期限与"第 2–5 日增量收益"的 IC，
    以及 p5 对 p1 逐日回归残差的增量 IC。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import F, T, load_axes, load_cube, load_label  # noqa: E402
from probe1_selection_bias import _mpearson, _rank  # noqa: E402
from ridge_signal import gram, predict, rank_gauss_label  # noqa: E402

dev = torch.device("cuda")
K = 10
PURGE = 6  # 5d 标签 + 缓冲


def shifted(lab: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(lab, np.nan)
    if k == 0:
        return lab.copy()
    out[:-k] = lab[k:]
    return out


def cum_label(lab: np.ndarray, a: int, b: int) -> np.ndarray:
    """sum(lab[t+a .. t+b])，任一缺失则 NaN。"""
    acc = np.zeros_like(lab)
    for j in range(a, b + 1):
        acc = acc + shifted(lab, j)
    return acc


def rank_ic_np(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = torch.from_numpy(pred).to(dev)
    q = torch.from_numpy(y).to(dev)
    m = torch.isfinite(p) & torch.isfinite(q)
    return _mpearson(_rank(torch.nan_to_num(p), m), _rank(torch.nan_to_num(q), m), m).cpu().numpy()


def part_a(lab: np.ndarray) -> None:
    cube = load_cube()
    lag_ic = np.zeros((K + 1, F))
    cnt = 0
    step = 25
    ys = [torch.from_numpy(shifted(lab, k)).to(dev) for k in range(K + 1)]
    sums = np.zeros((K + 1, F))
    for t0 in range(0, T, step):
        t1 = min(T, t0 + step)
        x = torch.from_numpy(np.ascontiguousarray(cube[:, t0:t1, :])).to(dev)
        mx = torch.isfinite(x)
        rx = _rank(torch.nan_to_num(x), mx)
        for k in range(K + 1):
            y = ys[k][t0:t1][None].expand(F, -1, -1)
            m = mx & torch.isfinite(y)
            ry = _rank(torch.nan_to_num(y), torch.isfinite(y))
            ic = _mpearson(rx, ry, m)  # (F,d)
            sums[k] += torch.nan_to_num(ic).sum(1).cpu().numpy()
        cnt += t1 - t0
        del x, mx, rx
    lag_ic = sums / cnt
    sign = np.sign(lag_ic[0])
    mean_curve = (lag_ic * sign).mean(1)
    print("\n[a] 400 单因子 sign·RankIC 滞后曲线 (k=0 为次日标签; 全样本 2017-24)")
    print("  k : " + " ".join(f"{k:6d}" for k in range(K + 1)))
    print("  IC: " + " ".join(f"{v:6.4f}" for v in mean_curve))
    print("  比: " + " ".join(f"{v / mean_curve[0]:6.2f}" for v in mean_curve))
    r1 = (lag_ic[1] * sign) / (lag_ic[0] * sign)
    r4 = (lag_ic[4] * sign) / (lag_ic[0] * sign)
    print(
        f"  IC(k=1)/IC(k=0) 分位 5/25/50/75/95: {np.percentile(r1, [5, 25, 50, 75, 95]).round(2)}"
    )
    print(
        f"  IC(k=4)/IC(k=0) 分位 5/25/50/75/95: {np.percentile(r4, [5, 25, 50, 75, 95]).round(2)}"
    )
    print(
        f"  快衰减因子 (IC1/IC0<0.5) 占比={np.mean(r1 < 0.5):.3f}; 慢因子 (IC4/IC0>0.5) 占比={np.mean(r4 > 0.5):.3f}"
    )


def fit_ridge(cube, y_rg, lab_for_val, tr, va, lams) -> tuple[torch.Tensor, float]:
    eye = torch.eye(F, dtype=torch.float64, device=dev)
    G, b, _ = gram(cube, y_rg, tr)
    best, bic = None, -1.0
    for lam in lams:
        w = torch.linalg.solve(G + lam * eye, b)
        ic = np.nanmean(rank_ic_np(predict(cube, w, va), lab_for_val[va]))
        if ic > bic:
            best, bic = lam, ic
    full = np.arange(0, int(va[-1]) + 1 - PURGE)
    G, b, _ = gram(cube, y_rg, full)
    return torch.linalg.solve(G + best * eye, b), best


def main() -> None:
    lab = load_label()
    part_a(lab)
    dates, _ = load_axes()
    yr = dates // 10000
    cube = load_cube()
    tr_end = int(np.where(yr <= 2021)[0][-1]) + 1
    tr = np.arange(0, tr_end - PURGE)
    va = np.where(yr == 2022)[0]
    te = np.where(yr >= 2023)[0]
    lams = (1e5, 1e6, 1e7, 3e7, 1e8, 1e9)

    y1 = rank_gauss_label(lab)
    c5 = cum_label(lab, 0, 4)
    inc = cum_label(lab, 1, 4)
    y5 = rank_gauss_label(c5)

    w1, l1 = fit_ridge(cube, y1, lab, tr, va, lams)
    w5, l5 = fit_ridge(cube, y5, c5, tr, va, lams)
    print(f"\nλ1={l1:g} λ5={l5:g}")
    p1, p5 = predict(cube, w1, te), predict(cube, w5, te)

    print("\n[b] Ridge-1d 样本外 (2023-24) 滞后曲线 RankIC(k)")
    cur = [np.nanmean(rank_ic_np(p1, shifted(lab, k)[te])) for k in range(K + 1)]
    print("  k : " + " ".join(f"{k:6d}" for k in range(K + 1)))
    print("  IC: " + " ".join(f"{v:6.4f}" for v in cur))
    cur5 = [np.nanmean(rank_ic_np(p5, shifted(lab, k)[te])) for k in range(K + 1)]
    print("  Ridge-5d IC: " + " ".join(f"{v:6.4f}" for v in cur5))

    print("\n[c] α1d vs α5d 对比 (测试期 RankIC mean / ICIR)")
    tgt = {"y1(次日)": lab, "cum5(t+1..t+5)": c5, "inc(第2-5日)": inc}
    for name, y in tgt.items():
        for pn, p in (("p1", p1), ("p5", p5)):
            ic = rank_ic_np(p, y[te])
            print(
                f"  {pn} -> {name:14s} IC={np.nanmean(ic):.4f} ICIR={np.nanmean(ic) / np.nanstd(ic):.2f}"
            )
    a = torch.from_numpy(p1).to(dev)
    b = torch.from_numpy(p5).to(dev)
    m = torch.isfinite(a) & torch.isfinite(b)
    rc = _mpearson(_rank(torch.nan_to_num(a), m), _rank(torch.nan_to_num(b), m), m).cpu().numpy()
    print(f"  日均截面秩相关 corr(p1,p5) = {np.nanmean(rc):.3f}")
    # p5 对 p1 逐日回归残差
    za = torch.where(m, a, torch.zeros_like(a))
    zb = torch.where(m, b, torch.zeros_like(b))
    n = m.sum(1, keepdim=True).clamp(min=1)
    za = za - (za.sum(1, keepdim=True) / n) * m
    zb = zb - (zb.sum(1, keepdim=True) / n) * m
    beta = (za * zb).sum(1, keepdim=True) / (za * za).sum(1, keepdim=True).clamp(min=1e-12)
    res = torch.where(m, zb - beta * za, torch.full_like(zb, float("nan"))).cpu().numpy()
    for name, y in tgt.items():
        ic = rank_ic_np(res, y[te])
        print(
            f"  p5⊥p1 残差 -> {name:14s} IC={np.nanmean(ic):.4f} ICIR={np.nanmean(ic) / np.nanstd(ic):.2f}"
        )


if __name__ == "__main__":
    main()
