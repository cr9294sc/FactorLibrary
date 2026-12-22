"""探针 3：同一特征/切分/标签下 Ridge vs LightGBM vs MLP（MSE / Pearson-IC 损失）。

切分：train 2017-01~2021-12（尾部 purge 2 日），val=2022（早停/选 λ），test=2023-01~2024-12，
所有模型仅用 train 拟合（test 预测不含 val 重拟合，保证口径一致）。
目标：逐日截面 rank-gauss(label)。评估：RankIC / Pearson IC(原始标签) / 预测日间秩自相关。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from common import F, N, load_axes, load_cube, load_label  # noqa: E402
from probe1_selection_bias import _mpearson, _rank  # noqa: E402
from ridge_signal import gram, rank_gauss_label  # noqa: E402

dev = torch.device("cuda")
PURGE = 2
rng = np.random.default_rng(0)


class Rows:
    def __init__(self, cube, lab, yg, days: np.ndarray, label_only: bool, sub: float = 1.0):
        xs, ys, yr, di, si = [], [], [], [], []
        for t in days:
            x = np.ascontiguousarray(np.asarray(cube[:, t, :]).T)  # (N,F)
            cov = np.isfinite(x).mean(1)
            m = cov >= 0.5
            if label_only:
                m &= np.isfinite(yg[t])
            if sub < 1.0:
                m &= rng.random(N) < sub
            idx = np.flatnonzero(m)
            xs.append(x[idx])
            ys.append(yg[t, idx])
            yr.append(lab[t, idx])
            di.append(np.full(len(idx), t, np.int32))
            si.append(idx.astype(np.int32))
        self.X = np.concatenate(xs)
        self.yg = np.concatenate(ys)
        self.yr = np.concatenate(yr)
        self.d = np.concatenate(di)
        self.s = np.concatenate(si)
        self.days = days

    def to_matrix(self, pred: np.ndarray, T: int) -> np.ndarray:
        out = np.full((T, N), np.nan, np.float32)
        out[self.d, self.s] = pred
        return out


def evaluate(name: str, pred_mat: np.ndarray, lab: np.ndarray, days: np.ndarray, tag: str) -> dict:
    p = torch.from_numpy(pred_mat[days]).to(dev)
    y = torch.from_numpy(lab[days]).to(dev)
    m = torch.isfinite(p) & torch.isfinite(y)
    pz, yz = torch.nan_to_num(p), torch.nan_to_num(y)
    ric = _mpearson(_rank(pz, m), _rank(yz, m), m).cpu().numpy()
    yw = torch.clamp(yz, -0.11, 0.11)  # 原始标签截断到涨跌停量级，避免极端值主导
    pic = _mpearson(pz, yz, m).cpu().numpy()
    pic_w = _mpearson(pz, yw, m).cpu().numpy()
    mm = torch.isfinite(p[1:]) & torch.isfinite(p[:-1])
    ac = _mpearson(_rank(pz[1:], mm), _rank(pz[:-1], mm), mm).cpu().numpy()
    r = {
        "model": name,
        "split": tag,
        "rankic": np.nanmean(ric),
        "icir": np.nanmean(ric) / np.nanstd(ric),
        "pearson": np.nanmean(pic),
        "pearson_w": np.nanmean(pic_w),
        "autocorr": np.nanmean(ac),
    }
    print(
        f"  {name:12s} {tag:4s} RankIC={r['rankic']:.4f} ICIR={r['icir']:.2f} "
        f"PearsonIC={r['pearson']:.4f} (截断{r['pearson_w']:.4f}) 预测日间秩自相关={r['autocorr']:.3f}"
    )
    return r


def run_ridge(cube, yg, tr_days, va, te, lab, T) -> np.ndarray:
    G, b, _ = gram(cube, yg, tr_days)
    eye = torch.eye(F, dtype=torch.float64, device=dev)
    best, bic = None, -1.0
    for lam in (1e5, 1e6, 3e6, 1e7, 3e7, 1e8):
        w = torch.linalg.solve(G + lam * eye, b).float()
        pv = (torch.from_numpy(np.nan_to_num(va.X)).to(dev) @ w).cpu().numpy()
        pm = va.to_matrix(pv, T)
        p = torch.from_numpy(pm[va.days]).to(dev)
        y = torch.from_numpy(lab[va.days]).to(dev)
        m = torch.isfinite(p) & torch.isfinite(y)
        ic = float(
            np.nanmean(
                _mpearson(_rank(torch.nan_to_num(p), m), _rank(torch.nan_to_num(y), m), m)
                .cpu()
                .numpy()
            )
        )
        if ic > bic:
            best, bic, wb = lam, ic, w
    print(f"  ridge best λ={best:g} val RankIC={bic:.4f}")
    return (torch.from_numpy(np.nan_to_num(te.X)).to(dev) @ wb).cpu().numpy(), (
        torch.from_numpy(np.nan_to_num(va.X)).to(dev) @ wb
    ).cpu().numpy()


def run_lgb(tr: Rows, va: Rows, te: Rows):
    t0 = time.time()
    dtr = lgb.Dataset(tr.X, tr.yg, params={"max_bin": 63}, free_raw_data=True)
    dva = lgb.Dataset(va.X, va.yg, reference=dtr)
    params = {
        "objective": "regression",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_data_in_leaf": 3000,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "max_bin": 63,
        "num_threads": 10,
        "verbose": -1,
        "seed": 0,
    }
    bst = lgb.train(
        params,
        dtr,
        num_boost_round=800,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    print(f"  lgbm best_iter={bst.best_iteration} 用时 {time.time() - t0:.0f}s")
    return bst.predict(te.X, num_iteration=bst.best_iteration), bst.predict(
        va.X, num_iteration=bst.best_iteration
    )


class Net(nn.Module):
    def __init__(self, d_in=F, h=512, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, h)
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Linear(h, 1)

    def forward(self, x):
        z = self.inp(x)
        for b in self.blocks:
            z = z + b(z)
        return self.out(z).squeeze(-1)


def day_pearson(p, y, d):
    """按 d（已排序的日分组 id 0..B-1）逐日 Pearson。"""
    B = int(d.max()) + 1
    cnt = torch.bincount(d, minlength=B).clamp(min=1).float()
    pm = torch.zeros(B, device=p.device).index_add_(0, d, p) / cnt
    ym = torch.zeros(B, device=p.device).index_add_(0, d, y) / cnt
    pc, yc = p - pm[d], y - ym[d]
    cov = torch.zeros(B, device=p.device).index_add_(0, d, pc * yc)
    vp = torch.zeros(B, device=p.device).index_add_(0, d, pc * pc)
    vy = torch.zeros(B, device=p.device).index_add_(0, d, yc * yc)
    return cov / (vp.sqrt() * vy.sqrt() + 1e-8)


def run_mlp(tr: Rows, va: Rows, te: Rows, loss_kind: str, epochs=14, bs_days=8, seed=0):
    torch.manual_seed(seed)
    Xtr = torch.from_numpy(np.nan_to_num(tr.X)).to(dev).half()
    ytr_g = torch.from_numpy(tr.yg).to(dev)
    ytr_r = torch.from_numpy(np.clip(np.nan_to_num(tr.yr), -0.11, 0.11)).to(dev)
    day_ids = torch.from_numpy(tr.d).to(dev)
    udays = np.unique(tr.d)
    starts = {int(t): int(i) for t, i in zip(*np.unique(tr.d, return_index=True), strict=False)}
    ends = {
        int(t): int(i)
        for t, i in zip(
            udays, list(np.unique(tr.d, return_index=True)[1][1:]) + [len(tr.d)], strict=False
        )
    }
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    Xva = torch.from_numpy(np.nan_to_num(va.X)).to(dev)
    Xte = torch.from_numpy(np.nan_to_num(te.X)).to(dev)

    def pred(X):
        net.eval()
        with torch.no_grad():
            return (
                torch.cat([net(X[i : i + 200000]) for i in range(0, len(X), 200000)]).cpu().numpy()
            )

    best, best_state = -1.0, None
    t0 = time.time()
    for _ep in range(epochs):
        net.train()
        perm = rng.permutation(udays)
        for i in range(0, len(perm), bs_days):
            ds = perm[i : i + bs_days]
            idx = torch.cat([torch.arange(starts[int(t)], ends[int(t)], device=dev) for t in ds])
            x = Xtr[idx].float()
            d = torch.unique(day_ids[idx], return_inverse=True)[1]
            p = net(x)
            if loss_kind == "mse_rg":
                loss = ((p - ytr_g[idx]) ** 2).mean()
            elif loss_kind == "ic_rg":
                loss = -day_pearson(p, ytr_g[idx], d).mean()
            elif loss_kind == "ic_raw":
                loss = -day_pearson(p, ytr_r[idx], d).mean()
            else:
                raise ValueError(loss_kind)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        pv = pred(Xva)
        p = torch.from_numpy(pv).to(dev)
        yv = torch.from_numpy(va.yg).to(dev)
        dv = torch.from_numpy(va.d).to(dev)
        dv = torch.unique(dv, return_inverse=True)[1]
        ic = float(day_pearson(p, yv, dv).mean())  # rank-gauss 目标上的 IC，作为早停代理
        if ic > best:
            best, best_state = ic, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    print(f"  mlp[{loss_kind}] best val IC(rg)={best:.4f} 用时 {time.time() - t0:.0f}s")
    return pred(Xte), pred(Xva)


def main() -> None:
    dates, _ = load_axes()
    yr = dates // 10000
    T = len(dates)
    cube, lab = load_cube(), load_label()
    yg = rank_gauss_label(lab)
    tr_end = int(np.where(yr <= 2021)[0][-1]) + 1
    tr_days = np.arange(0, tr_end - PURGE)
    va_days = np.where(yr == 2022)[0]
    te_days = np.where(yr >= 2023)[0]

    t0 = time.time()
    va = Rows(cube, lab, yg, va_days, label_only=True)
    te = Rows(cube, lab, yg, te_days, label_only=False)
    tr = Rows(cube, lab, yg, tr_days, label_only=True, sub=0.6)  # 内存预算：约 2.5M 行
    print(
        f"数据装载 {time.time() - t0:.0f}s: train={len(tr.yg):,} val={len(va.yg):,} test={len(te.d):,} 行, "
        f"X(train)={tr.X.nbytes / 1e9:.1f}GB"
    )
    res = []

    def report(name, pt, pv):
        res.append(evaluate(name, va.to_matrix(pv, T), lab, va_days, "val"))
        res.append(evaluate(name, te.to_matrix(pt, T), lab, te_days, "test"))

    pt, pv = run_ridge(cube, yg, tr_days, va, te, lab, T)
    report("ridge", pt, pv)
    for kind in ("mse_rg", "ic_rg", "ic_raw"):
        pt, pv = run_mlp(tr, va, te, kind)
        report(f"mlp_{kind}", pt, pv)
    # LightGBM 再子采样（约 1.6M 行）以控制时间
    sub_idx = rng.random(len(tr.yg)) < 0.67
    tr_s = Rows.__new__(Rows)
    for k in ("X", "yg", "yr", "d", "s"):
        setattr(tr_s, k, getattr(tr, k)[sub_idx])
    pt, pv = run_lgb(tr_s, va, te)
    report("lgbm", pt, pv)
    np.save(
        Path(__file__).resolve().parents[2] / "runs/probes/probe3_results.npy",
        res,
        allow_pickle=True,
    )


if __name__ == "__main__":
    main()
