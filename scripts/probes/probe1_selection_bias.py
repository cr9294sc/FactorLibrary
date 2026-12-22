"""探针 1：anon400 上游选择偏差/样本外衰减审计（GPU 逐日截面 IC，不触碰核心包）。

输出 runs/probes/probe1_ic.npz 与汇总表。RankIC 逐日对每个因子与标签做掩码 Spearman。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, F, T, load_axes, load_cube, load_label  # noqa: E402

dev = torch.device("cuda")
OUT = ROOT / "runs/probes"
OUT.mkdir(parents=True, exist_ok=True)


def _rank(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """沿最后一维做掩码秩 (0..n-1)；无效位置置 0 并由 m 屏蔽。"""
    big = torch.where(m, x, torch.full_like(x, float("inf")))
    r = big.argsort(-1).argsort(-1).to(torch.float32)
    return torch.where(m, r, torch.zeros_like(r))


def _mpearson(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    mf = m.to(torch.float32)
    n = mf.sum(-1).clamp(min=1)
    a = torch.where(m, a, torch.zeros_like(a))
    b = torch.where(m, b, torch.zeros_like(b))
    ma = a.sum(-1, keepdim=True) / n[..., None]
    mb = b.sum(-1, keepdim=True) / n[..., None]
    da = (a - ma) * mf
    db = (b - mb) * mf
    cov = (da * db).sum(-1)
    den = (da.pow(2).sum(-1) * db.pow(2).sum(-1)).sqrt()
    out = cov / den
    out[n < 30] = float("nan")
    return out


def main() -> None:
    cube, lab = load_cube(), load_label()
    ic_p = np.full((F, T), np.nan, np.float32)
    ic_r = np.full((F, T), np.nan, np.float32)
    step = 40
    for t0 in range(0, T, step):
        t1 = min(T, t0 + step)
        x = torch.from_numpy(np.ascontiguousarray(cube[:, t0:t1, :])).to(dev)  # (F,d,N)
        y = torch.from_numpy(lab[t0:t1]).to(dev)[None].expand(F, -1, -1)
        m = torch.isfinite(x) & torch.isfinite(y)
        xs = torch.nan_to_num(x)
        ys = torch.nan_to_num(y)
        ic_p[:, t0:t1] = _mpearson(xs, ys, m).cpu().numpy()
        ic_r[:, t0:t1] = _mpearson(_rank(xs, m), _rank(ys, m), m).cpu().numpy()
        del x, y, m, xs, ys
        print(f"{t1}/{T}", end="\r", flush=True)
    np.savez(OUT / "probe1_ic.npz", ic_p=ic_p, ic_r=ic_r)
    report(ic_r, ic_p)


def report(ic_r: np.ndarray, ic_p: np.ndarray) -> None:
    dates, _ = load_axes()
    yr = (dates // 10000).astype(int)
    A = yr <= 2021
    B = yr == 2022
    C = yr >= 2023
    mean = lambda ic, s: np.nanmean(ic[:, s], axis=1)  # noqa: E731
    std = lambda ic, s: np.nanstd(ic[:, s], axis=1)  # noqa: E731
    for tag, ic in (("RankIC", ic_r), ("PearsonIC", ic_p)):
        a, b, c = mean(ic, A), mean(ic, B), mean(ic, C)
        sa = np.sign(a)
        print(f"\n===== {tag} =====")
        print(
            f"mean|IC| A(17-21)={np.abs(a).mean():.4f} B(22)={np.abs(b).mean():.4f} C(23-24)={np.abs(c).mean():.4f}"
        )
        print(f"同号率(A符号==C符号)={np.mean(sa == np.sign(c)):.3f}")
        print(
            f"样本外保留率 mean(sign_A*IC_C)/mean|IC_A| = {np.mean(sa * c) / np.abs(a).mean():.3f}"
        )
        from scipy.stats import spearmanr

        print(f"跨因子 Spearman(IC_A, IC_C)={spearmanr(a, c).statistic:.3f}")
        tA = a / (std(ic, A) / np.sqrt(A.sum()))
        tC = c / (std(ic, C) / np.sqrt(C.sum()))
        print(
            f"|t|>3 占比: A={np.mean(np.abs(tA) > 3):.3f} C={np.mean(np.abs(tC) > 3):.3f}; 最小|t| A={np.abs(tA).min():.1f} C={np.abs(tC).min():.1f}"
        )
        print(
            f"C 段 sign_A*IC_C 分位 (5/25/50/75/95): {np.percentile(sa * c, [5, 25, 50, 75, 95]).round(4)}"
        )
        top = np.argsort(-np.abs(a))[:50]
        print(
            f"A 段 Top50: mean|IC_A|={np.abs(a[top]).mean():.4f}, 保留 sign*IC_C={np.mean(sa[top] * c[top]):.4f}"
        )
        print("分年度 mean(sign_full*IC) :")
        sfull = np.sign(np.nanmean(ic, axis=1))
        for y in range(2017, 2025):
            s = yr == y
            print(f"  {y}: {np.mean(sfull * np.nanmean(ic[:, s], axis=1)):.4f}")


if __name__ == "__main__":
    main()
