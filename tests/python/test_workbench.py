"""FactorLibrary 双市场研发工作台与 FastAPI REST API 测试套件 (tests/python/test_workbench.py)。

涵盖：
1. `FactorWorkbenchService` 双市场 (`futures` | `stocks`) 惰性加载、合成面板与真实面板切换；
2. P1 体检、真实 `1d` K 线浏览器、`1m` 扩展包挂载与 `FeatureSet` CRUD；
3. P2 双模态因子定义、声明式后处理与静态探针预热推导；
4. P3 双层回测执行、不可变版本锁定、HTML 报告及多因子 A/B 严格交集对比；
5. P4 配方冻结 (`ResearchRecipe`) 与独立后台子进程派发/轮询/取消闭环；
6. P5 因子库隔离、三关准入批量审计 (`core/admission_audit.py`) 与状态流转；
7. FastAPI `TestClient` 路由隔离、`/api/pipeline/run` 410 下线校验与 ES 模块静态资源打包检验。
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from factorlib.core.synthetic import (
    create_synthetic_futures_panel,
    create_synthetic_stocks_panel,
)
from factorlib.core.workbench import FactorWorkbenchService
from factorlib.workbench_server import create_app, parse_args, resolve_frontend_dir
from fastapi.testclient import TestClient


def test_synthetic_futures_and_stocks_panel_creation():
    """验证期货与 A 股内置合成面板均具备完整标准字段、掩码与因果标签。"""
    f_panel = create_synthetic_futures_panel(n_days=60, seed=10)
    assert f_panel.shape == (60, 10)
    assert "close" in f_panel.fields
    assert "ry_ann" in f_panel.fields
    assert "wh_z60" in f_panel.fields
    assert "y_5" in f_panel.labels

    s_panel = create_synthetic_stocks_panel(n_days=80, n_symbols=20, seed=20)
    assert s_panel.shape == (80, 20)
    assert "close" in s_panel.fields
    assert "turnover_rate" in s_panel.fields
    assert "sector" in s_panel.fields
    assert "y_5" in s_panel.labels
    assert "bench_ret" in s_panel.aux_fields


def test_workbench_service_dual_market_context_kline_and_featureset(tmp_path: Path):
    """测试双市场上下文隔离、1d 真实 K 线提取与 FeatureSet CRUD。"""
    db_path = tmp_path / "test_factors.sqlite"
    runs_dir = tmp_path / "runs"
    svc = FactorWorkbenchService(
        panel_dir=Path("data/derived/futures/v1"),
        db_path=db_path,
        runs_dir=runs_dir,
        force_synthetic=True,
    )

    f_ctx = svc.get_context(market="futures")
    s_ctx = svc.get_context(market="stocks")
    assert f_ctx["market"] == "futures"
    assert s_ctx["market"] == "stocks"
    assert f_ctx["panel_info"]["n_symbols"] == 10
    assert s_ctx["panel_info"]["n_symbols"] == 40
    assert f_ctx["execution_rules"]["allow_short"] is True
    assert s_ctx["execution_rules"]["allow_short"] is False

    # K 线读取真实 OHLCV 与组合归一化序列
    kl = svc.get_kline(market="stocks", range_bars=40)
    assert kl["market"] == "stocks"
    assert len(kl["bars"]) == 40
    assert len(kl["symbols"]) == 40
    assert len(kl["basket_series"]) >= 1

    # FeatureSet 市场隔离 CRUD
    f_sets = svc.list_feature_sets(market="futures")
    s_sets = svc.list_feature_sets(market="stocks")
    assert len(f_sets) >= 1 and f_sets[0]["market"] == "futures"
    assert len(s_sets) >= 1 and s_sets[0]["market"] == "stocks"

    saved = svc.save_feature_set(
        {
            "name": "fs_custom_alpha",
            "description": "自定义测试特征池",
            "base_fields": ["close", "volume"],
            "operators": ["ts_mean", "cs_zscore"],
            "windows": [5, 20],
        },
        market="stocks",
    )
    assert saved["feature_set"]["name"] == "fs_custom_alpha"
    assert saved["feature_set"]["market"] == "stocks"


def test_workbench_service_probe_and_draft(tmp_path: Path):
    """测试双模态因子探针与草稿保存。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "test_factors.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
    )

    defn_expr = {
        "name": "test_carry",
        "factor_type": "expression",
        "expression": "ry_ann + pct_change(close, 5)",
        "postprocess": "baseUniMask,trdMask,MAD:3.0,indNeut,zScore,emadecay:3",
    }
    probe_res = svc.probe(defn_expr, market="futures")
    assert probe_res["status"] == "ok"
    assert probe_res["execution_requirements"]["total_required_lookback"] >= 5

    draft_res = svc.save_draft(defn_expr, market="futures")
    assert draft_res["status"] == "ok"
    assert draft_res["factor_id"] is not None


def test_workbench_service_run_workflow_dual_layer_both_markets(tmp_path: Path):
    """测试期货与 A 股双层回测工作流、物化与版本锁定。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "test_factors.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
    )

    res_f = svc.run_workflow(
        {
            "name": "alpha_fut_test",
            "factor_type": "expression",
            "expression": "cs_zscore(ry_ann) + cs_zscore(pct_change(close, 10))",
            "postprocess": "standard",
            "n_quantiles": 5,
        },
        market="futures",
    )
    assert res_f["status"] == "ok"
    assert res_f["version_locked"] == 1
    assert res_f["v4_stats"]["schema_version"] == "v4"
    assert len(res_f["backtest"]["series"]["equity"]) > 0

    res_s = svc.run_workflow(
        {
            "name": "alpha_stk_test",
            "factor_type": "expression",
            "expression": "-cs_zscore(pct_change(close, 10))",
            "postprocess": "minimal",
            "n_quantiles": 5,
        },
        market="stocks",
    )
    assert res_s["status"] == "ok"
    assert res_s["market"] == "stocks"
    assert Path(res_s["report_path"]).exists()


def test_workbench_audit_and_ab_compare(tmp_path: Path):
    """测试三关准入审计 (关1去重 + 关2正交残差 + 关3消融) 与多因子 A/B 对比。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "test_factors.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
    )
    init_res = svc.init_seed_factors(market="futures")
    seed_ids = init_res["registered_ids"]
    assert len(seed_ids) >= 3

    # 激活前 2 个种子因子作为基线库，第 3 个作为 candidate 进行三关审计
    svc.update_factor_status(seed_ids[0], status="active", market="futures")
    svc.update_factor_status(seed_ids[1], status="active", market="futures")
    svc.update_factor_status(seed_ids[2], status="candidate", market="futures")

    audit_res = svc.batch_audit_factors(
        {"factor_ids": [seed_ids[2]], "horizon": 5}, market="futures"
    )
    assert audit_res["status"] == "ok"
    assert len(audit_res["results"]) == 1
    rep = audit_res["results"][0]
    assert "gate1_pass" in rep and "gate2_pass" in rep and "gate3_pass" in rep
    assert "residual_icir" in rep and "delta_sharpe" in rep

    # 多因子 A/B 对比 (2~6 因子)
    cmp_res = svc.compare_factors_ab({"factor_ids": seed_ids[:3], "horizon": 5}, market="futures")
    assert len(cmp_res["factors"]) == 3
    assert len(cmp_res["corr_matrix"]) == 3
    assert cmp_res["intersection_window"]["n_days"] > 0
    assert len(cmp_res["orthogonal_residual"]["cum_residual_ic"]) > 0


def test_workbench_fastapi_endpoints_and_async_subprocess(tmp_path: Path):
    """测试 FastAPI 单栈路由、市场隔离、410 废弃校验及异步子进程完整闭环。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "api_factors.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
    )
    app = create_app(service=svc)

    with TestClient(app) as client:
        # 1. 前端静态模块化资源
        for path in (
            "/",
            "/styles.css",
            "/main.js",
            "/api.js",
            "/state.js",
            "/router.js",
            "/components/charts.js",
            "/pages/data.js",
            "/pages/lab.js",
            "/pages/compare.js",
            "/pages/mining.js",
            "/pages/registry.js",
        ):
            r = client.get(path)
            assert r.status_code == 200, f"GET {path} failed: {r.status_code}"

        # 2. 旧阻塞接口 /api/pipeline/run 必须返回 410 Gone
        r_gone = client.post("/api/pipeline/run", json={})
        assert r_gone.status_code == 410

        # 3. 非法市场名校验
        r_bad_mk = client.get("/api/crypto/context")
        assert r_bad_mk.status_code == 422

        # 4. 非法 JSON 请求体返回 400
        r_bad_json = client.post(
            "/api/futures/probe",
            content=b"{invalid json",
            headers={"Content-Type": "application/json"},
        )
        assert r_bad_json.status_code == 400

        # 5. 双市场隔离上下文与探针
        r_f = client.get("/api/futures/context")
        r_s = client.get("/api/stocks/context")
        assert r_f.status_code == 200 and r_f.json()["market"] == "futures"
        assert r_s.status_code == 200 and r_s.json()["market"] == "stocks"

        # 6. 异步后台子进程派发 (PyTorch 1d DL Alpha) -> 轮询完成 -> 产出 candidate
        r_launch = client.post(
            "/api/futures/runs",
            json={
                "kind": "dl",
                "target_label": "y_5",
                "seed": 42,
                "params": {
                    "model": "gated_mlp",
                    "seq_len": 8,
                    "epochs": 3,
                    "n_folds": 2,
                    "n_seeds": 2,
                    "purge_window": 5,
                    "device": "cpu",
                },
            },
        )
        assert r_launch.status_code == 202
        launch_data = r_launch.json()
        run_id = launch_data["run_id"]
        assert launch_data["pid"] > 0
        assert launch_data["recipe_id"].startswith("rcp_")

        # 轮询等待独立子进程结束
        final_detail = None
        for _ in range(80):
            r_det = client.get(f"/api/futures/runs/{run_id}")
            assert r_det.status_code == 200
            det = r_det.json()
            if det["status"] in ("completed", "failed", "cancelled"):
                final_detail = det
                break
            time.sleep(0.25)

        assert final_detail is not None, "后台异步子进程未在预期时间内完成"
        assert final_detail["status"] == "completed", final_detail.get("log_tail")
        assert len(final_detail["produced_factors"]) >= 1
        assert final_detail["produced_factors"][0]["status"] == "candidate"
        assert final_detail["produced_factors"][0]["factor_type"] == "dl_alpha"

        # 确认 stocks 市场下的 run 与 factor 均与 futures 严格隔离
        assert all(x["run_id"] != run_id for x in client.get("/api/stocks/runs").json())
        assert client.get("/api/stocks/factors").json() == []


def test_workbench_frontend_packaging_and_cli_args(tmp_path: Path):
    """验证前端双市场 ES 模块静态资源打包、HTTP 200 可访问性、语法合法性及 CLI 参数解析。"""
    import re
    import shutil
    import subprocess

    fdir = resolve_frontend_dir()
    assert fdir.is_dir()
    assert fdir.parent.name == "factorlib"

    closed_loop_modules = (
        "closed_loop/app.js",
        "closed_loop/state.js",
        "closed_loop/api.js",
        "closed_loop/market_schema.js",
        "closed_loop/stage1_data.js",
        "closed_loop/stage2_factors.js",
        "closed_loop/stage3_predictions.js",
        "closed_loop/stage4_positions.js",
        "closed_loop/stage5_orders.js",
        "closed_loop/stage6_returns.js",
        "closed_loop/export_modal.js",
        "closed_loop/charts.js",
    )
    for asset in (
        "index.html",
        "styles/editorial.css",
        *closed_loop_modules,
        "styles.css",
        "main.js",
        "api.js",
        "state.js",
        "router.js",
        "components/charts.js",
        "pages/data.js",
        "pages/lab.js",
        "pages/compare.js",
        "pages/mining.js",
        "pages/registry.js",
    ):
        assert (fdir / asset).is_file(), f"缺少前端资源 {asset}"

    # 校验 ES 模块相对导入均带 .js 后缀且指向真实文件
    import_re = re.compile(r"""(?:from|import)\s+['"](\.[^'"]+)['"]""")
    for mod in closed_loop_modules:
        mod_path = fdir / mod
        src = mod_path.read_text(encoding="utf-8")
        for rel in import_re.findall(src):
            assert rel.endswith(".js"), f"{mod} 存在无 .js 后缀相对导入: {rel}"
            resolved = (mod_path.parent / rel).resolve()
            assert resolved.is_file(), f"{mod} 导入目标不存在: {rel}"

    # 校验 FastAPI StaticFiles 返回 HTTP 200 及正确 MIME 类型
    svc = FactorWorkbenchService(
        db_path=tmp_path / "fe_check.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="stocks",
    )
    app = create_app(svc)
    client = TestClient(app)
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert '<script type="module" src="/closed_loop/app.js"></script>' in r_idx.text
    assert 'href="/styles/editorial.css"' in r_idx.text

    r_css = client.get("/styles/editorial.css")
    assert r_css.status_code == 200
    assert "text/css" in r_css.headers.get("content-type", "")

    for mod in closed_loop_modules:
        r_mod = client.get(f"/{mod}")
        assert r_mod.status_code == 200, f"GET /{mod} 返回 {r_mod.status_code}"
        ctype = r_mod.headers.get("content-type", "").lower()
        assert "javascript" in ctype or "ecmascript" in ctype, f"/{mod} MIME 异常: {ctype}"

    # 若环境具备 node，校验全部 ES 模块零语法错误
    node_bin = shutil.which("node")
    if node_bin:
        for mod in closed_loop_modules:
            proc = subprocess.run(
                [node_bin, "--input-type=module", "--check"],
                input=(fdir / mod).read_text(encoding="utf-8"),
                text=True,
                capture_output=True,
                check=False,
            )
            assert proc.returncode == 0, f"{mod} ES 模块语法错误:\n{proc.stderr}"

    args = parse_args(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "9001",
            "--market",
            "stocks",
            "--synthetic",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.host == "0.0.0.0"
    assert args.port == 9001
    assert args.market == "stocks"
    assert args.synthetic is True
    assert args.log_level == "DEBUG"


def test_workbench_probe_quantile_hist_and_mcp_stock_templates(
    tmp_path: Path,
) -> None:
    """验证 P2 探针分位数分布直方图输出及 A 股 MCP 基准因子对账元数据。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_mcp.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
    )
    wb_client = TestClient(create_app(svc))

    # 1. P2 探针返回耗时、覆盖率与 20 分箱分布直方图
    probe_res = wb_client.post(
        "/api/futures/probe",
        json={
            "name": "probe_hist_test",
            "factor_type": "expression",
            "expression": "cs_zscore(pct_change(close, 10))",
            "postprocess": ["baseUniMask", "zScore"],
        },
    )
    assert probe_res.status_code == 200
    p_data = probe_res.json()
    assert p_data["status"] == "ok"
    assert "elapsed_ms" in p_data and p_data["elapsed_ms"] >= 0.0
    assert "coverage" in p_data and 0.0 <= p_data["coverage"] <= 1.0
    assert "quantile_hist" in p_data and len(p_data["quantile_hist"]) == 20

    # 2. A 股上下文仅包含 Volume_Price_2_H5_2 唯一 MCP 黄金基准因子模板，且 workflow 返回 mcp_benchmark
    stk_ctx = wb_client.get("/api/stocks/context").json()
    tpl_names = [t["name"] for t in stk_ctx["authoring_templates"]]
    assert "Volume_Price_2_H5_2" in tpl_names
    assert "Tech_Trend_VP_1_Rev" not in tpl_names

    wf_res = wb_client.post(
        "/api/stocks/workflow/run",
        json={
            "name": "Volume_Price_2_H5_2",
            "factor_type": "expression",
            "expression": "-ts_std(c2c_ret, 10)",
            "postprocess": ["baseUniMask", "trdMask", "zScore"],
            "materialize": False,
            "lock_version": False,
        },
    )
    assert wf_res.status_code == 200
    wf_data = wf_res.json()
    assert wf_data["mcp_benchmark"] is not None
    assert wf_data["mcp_benchmark"]["run_id"] == "bt_bb3a04da6b20456ab444dcb7e5450949"
    assert "portfolio_summary" in wf_data["v4_stats"]
    assert "long_short" in wf_data["v4_stats"]["portfolio_summary"]
    assert wf_data["v4_stats"]["group_analysis"]["n_quantiles"] == 10


def test_stocks_six_stage_closed_loop_endpoints(tmp_path: Path) -> None:
    """验证 A 股六阶闭环工作台 API (1.Data -> 2.Factors -> 3.Predictions -> 4.Positions -> 5.Orders -> 6.Returns & Export)。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_closed_loop.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="stocks",
    )
    client = TestClient(create_app(svc))

    # Stage 1: Status & Reload
    r_st = client.get("/api/stocks/closed-loop/status")
    assert r_st.status_code == 200
    st_data = r_st.json()
    assert st_data["status"] == "ok"
    assert "rq" in st_data and "barra" in st_data

    r_rel = client.post(
        "/api/stocks/closed-loop/reload",
        json={"rq_path": "data/derived/stocks/rq", "barra_path": "data/derived/stocks/barra"},
    )
    assert r_rel.status_code == 200
    assert r_rel.json()["action_result"]["status"] == "loaded"

    # Stage 3: Synthesize Prediction Signal (from Stage 2 staged factors)
    pred_payload = {
        "data": {
            "target_label": "y_5",
            "bridge_alignment": "T_close",
            "min_symbol_match_ratio": 0.90,
        },
        "method": "direct",
        "factors": [
            {
                "id": 1,
                "name": "rev_5d",
                "type": "expression",
                "code": "-ts_sum(c2c_ret, 5)",
                "postprocess": [{"op": "MAD", "param": "3.0"}, {"op": "zScore", "param": ""}],
            }
        ],
        "direct": {"weights": {"1": 1.0}, "zscore": True},
    }
    r_pred = client.post("/api/stocks/closed-loop/predictions", json=pred_payload)
    assert r_pred.status_code == 200
    pred_data = r_pred.json()
    assert pred_data["status"] == "ok"
    assert pred_data["signal_id"].startswith("sig_")
    assert pred_data["symbol_match_ratio"] >= 90.0

    # Stage 4: Single-Day Solve Diagnostic
    r_solve = client.post(
        "/api/stocks/closed-loop/solve-day",
        json={
            "data": pred_payload["data"],
            "signal_id": pred_data["signal_id"],
            "positions": {
                "mode": "qp",
                "solver_priority": "MOSEK, CLARABEL, OSQP",
                "risk_aversion": 1.5,
                "turnover_penalty": 0.0015,
                "style_bounds": [{"factor": "SIZE", "bound": 0.15}],
            },
        },
    )
    assert r_solve.status_code == 200
    solve_data = r_solve.json()
    assert solve_data["status"] == "ok"
    assert solve_data["n_pos"] > 0

    # Stage 5 & 6: Full Backtest (Rule Mode & QP Mode) + CSV download
    bt_payload = {
        **pred_payload,
        "signal_id": pred_data["signal_id"],
        "positions": {
            "mode": "rule",
            "rule": {
                "method": "topn",
                "param_n": 10,
                "weighting": "signal",
                "rebal_days": 2,
                "industry_neutral": True,
                "max_single_weight": 0.15,
                "rebalance_buffer": 0.0002,
            },
        },
        "orders": {
            "exec_price": "open_adj",
            "price_basis": "hfq",
            "initial_capital": 10000000,
            "reserve_cash": 0.02,
            "t_plus_1": True,
            "lot_100": True,
            "block_suspended": True,
            "block_limit": True,
            "fee_mode": "asymmetric",
            "commission_bps": 1.0,
            "min_commission": 5.0,
            "stamp_duty_bps": 5.0,
            "transfer_fee_bps": 0.1,
            "slippage_bps": 1.0,
            "slip_ticks": 1.0,
        },
    }
    r_bt = client.post("/api/stocks/closed-loop/backtest", json=bt_payload)
    assert r_bt.status_code == 200
    bt_data = r_bt.json()
    assert bt_data["status"] == "ok"
    assert len(bt_data["series"]["nav"]) > 10
    assert len(bt_data["quantiles"]) == 5
    assert len(bt_data["barraStyles"]) == 10
    assert len(bt_data["yearlyStats"]) >= 1

    r_csv = client.get(bt_data["csvUrl"])
    assert r_csv.status_code == 200
    assert "trading_date,equity" in r_csv.text
    assert "attachment;" in r_csv.headers.get("content-disposition", "")

    # Top Header Export (YAML + CLI + strategy.py)
    r_exp = client.post("/api/stocks/closed-loop/export", json=bt_payload)
    assert r_exp.status_code == 200
    exp_data = r_exp.json()
    assert "backtest.yaml" in exp_data["combined_yaml"]
    assert "run_stocks_backtest.py" in exp_data["cli_command"]
    assert "def " in exp_data["strategy_py"] or "class " in exp_data["strategy_py"]


def test_stocks_closed_loop_11_fixes(tmp_path: Path) -> None:
    """回归验证前端测试报告暴露的 11 项问题修复（异步任务队列、Custom StrategyBase、LP+Hysteresis、对齐透传、G1-G5、CSV下载头、UI控件）。"""
    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_fixes.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="stocks",
    )
    client = TestClient(create_app(svc))

    # 1. Stage 3 signal synthesis
    pred_payload = {
        "data": {
            "target_label": "y_5",
            "bridge_alignment": "T_close",
            "min_symbol_match_ratio": 0.90,
        },
        "method": "direct",
        "factors": [
            {
                "id": 1,
                "name": "rev_5d",
                "type": "expression",
                "code": "-ts_sum(c2c_ret, 5)",
                "postprocess": [{"op": "zScore", "param": ""}],
            }
        ],
        "direct": {"weights": {"1": 1.0}, "zscore": True},
    }
    r_pred = client.post("/api/stocks/closed-loop/predictions", json=pred_payload)
    assert r_pred.status_code == 200
    sig_id = r_pred.json()["signal_id"]

    # 2. BUG-02: Pure LP mode + hysteresis_band in solve-day & backtest
    lp_payload = {
        **pred_payload,
        "signal_id": sig_id,
        "positions": {
            "mode": "qp",
            "optimization_mode": "lp",
            "risk_aversion": 2.5,
            "turnover_penalty": 0.002,
            "hysteresis_band": 0.002,
            "max_single_weight": 0.15,
            "max_daily_turnover": 0.5,
            "extensions": {"horizon": {"persistence": 0.35, "discount": 0.8}},
        },
        "orders": {
            "exec_price": "open_adj",
            "price_basis": "hfq",
            "initial_capital": 10_000_000,
            "invest_ratio": 0.90,
            "fee_mode": "flat",
            "flat_fee_rate": 0.003,
        },
    }
    r_lp_day = client.post("/api/stocks/closed-loop/solve-day", json=lp_payload)
    assert r_lp_day.status_code == 200
    lp_day = r_lp_day.json()
    assert lp_day["status"] == "ok"
    # BUG-04: invest_ratio=0.90 must result in ~90% sum_weights, NOT clamped to 98%
    assert 0.85 <= lp_day["sum_weights"] <= 0.92, lp_day["sum_weights"]

    # 3. BUG-02: Custom StrategyBase execution (1-day diagnostic & async backtest task)
    custom_code = """
import numpy as np
import pandas as pd
from factorsim.pcmaster.StrategyBase import StrategyBase

class PatientRebalancer(StrategyBase):
    def generate_positions(self, signals, last_hold):
        cap = float(self.config.get("h_max", 0.15))
        s = pd.Series(signals).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        ranks = s.rank(pct=True)
        w = (ranks ** 2).clip(lower=0.0)
        if float(w.sum()) <= 1e-12:
            w = pd.Series(1.0 / max(1, len(s)), index=s.index)
        w = (w / float(w.sum())).clip(upper=cap)
        return w / float(w.sum())
"""
    custom_payload = {
        **pred_payload,
        "signal_id": sig_id,
        "positions": {
            "mode": "custom",
            "custom": {
                "strategy_class": "PatientRebalancer",
                "code": custom_code,
                "config": {"h_max": 0.15},
            },
        },
        "orders": {
            "exec_price": "open_adj",
            "price_basis": "hfq",
            "initial_capital": 10_000_000,
            "invest_ratio": 0.90,
            "fee_mode": "flat",
            "flat_fee_rate": 0.003,
        },
    }
    r_cust_day = client.post("/api/stocks/closed-loop/solve-day", json=custom_payload)
    assert r_cust_day.status_code == 200
    assert r_cust_day.json()["solver_used"] == "StrategyBase:PatientRebalancer"
    assert abs(r_cust_day.json()["sum_weights"] - 0.90) <= 0.02

    # Also verify local_backtest/strategy.py (LowVolIndustryNeutralStrategy) loads and solves via shim
    local_strat = Path("local_backtest/strategy.py")
    if local_strat.is_file():
        r_src = client.get(
            "/api/stocks/closed-loop/strategy-source", params={"path": "local_backtest/strategy.py"}
        )
        assert r_src.status_code == 200
        local_payload = {
            **pred_payload,
            "signal_id": sig_id,
            "positions": {
                "mode": "custom",
                "custom": {
                    "strategy_class": "LowVolIndustryNeutralStrategy",
                    "code": r_src.json()["code"],
                    "config": {"h_max": 0.10, "tvr": 0.5, "mode": "horizon"},
                },
            },
            "orders": {"invest_ratio": 0.90},
        }
        r_local_day = client.post("/api/stocks/closed-loop/solve-day", json=local_payload)
        assert r_local_day.status_code == 200
        assert r_local_day.json()["solver_used"] == "StrategyBase:LowVolIndustryNeutralStrategy"

    # 4. BUG-01 & BUG-08: Async backtest task queue (202 Accepted -> task polling -> completed)
    r_start = client.post("/api/stocks/closed-loop/backtest/start", json=custom_payload)
    assert r_start.status_code == 202
    task_id = r_start.json()["task_id"]
    assert task_id.startswith("bt_task_")

    # Concurrent status & export must respond immediately while task runs
    assert client.get("/api/stocks/closed-loop/status").status_code == 200

    task_final = None
    for _ in range(100):
        r_t = client.get(f"/api/stocks/closed-loop/tasks/{task_id}")
        assert r_t.status_code == 200
        snap = r_t.json()
        if snap["status"] in ("completed", "failed"):
            task_final = snap
            break
        time.sleep(0.1)

    assert task_final is not None
    assert task_final["status"] == "completed", task_final.get("error")
    bt_res = task_final["result"]
    assert "PatientRebalancer" in bt_res["posSummary"]
    # BUG-04: average position should stay near 90%
    assert 0.80 <= bt_res["execStats"]["avgPos"] <= 0.95, bt_res["execStats"]
    # BUG-05: G1-G5 quantile returns must be populated from v4_stats.group_analysis.summary
    assert len(bt_res["quantiles"]) == 5
    assert any(abs(q) > 1e-6 for q in bt_res["quantiles"]), bt_res["quantiles"]

    # 5. BUG-03: Export YAML & CLI preserves Stage 3 ext_align_override=T_exec
    exp_payload = {
        "data": {
            "bridge_alignment": "T_close",
            "start_date": "2024-01-01",
            "end_date": "2025-07-02",
        },
        "factors": {"pool": [], "current_postprocess": []},
        "predictions": {
            "method": "ext",
            "ext_parquet_path": "data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet",
            "ext_align_override": "T_exec",
        },
        "ext": {
            "parquet_path": "data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet",
            "align_override": "T_exec",
        },
        "positions": lp_payload["positions"],
        "orders": lp_payload["orders"],
    }
    r_exp = client.post("/api/stocks/closed-loop/export", json=exp_payload)
    assert r_exp.status_code == 200
    exp = r_exp.json()
    assert "input_signal_alignment: T_exec" in exp["backtest_yaml"]
    assert "--align T_exec" in exp["cli_command"]
    assert "invest_ratio: 0.9" in exp["backtest_yaml"]
    assert "cash_reserve_ratio: 0.1" in exp["backtest_yaml"]
    assert "reserve_cash:" not in exp["backtest_yaml"]
    assert "reserve_cash: 0.9" in exp["factorsim_config_yaml"]
    assert "--invest-ratio 0.9000" in exp["cli_command"]
    assert "optimization_mode: lp" in exp["backtest_yaml"]
    assert "hysteresis_band: 0.002" in exp["backtest_yaml"]

    # 验证导出的 execution 段 (invest_ratio / cash_reserve_ratio) 可被 load_stock_backtest_config 无错回读
    import yaml as _yaml
    from factorlib.core.config import load_stock_backtest_config

    parsed_bt = _yaml.safe_load(exp["backtest_yaml"])
    assert parsed_bt["execution"]["invest_ratio"] == pytest.approx(0.9)
    assert parsed_bt["execution"]["cash_reserve_ratio"] == pytest.approx(0.1)
    assert "reserve_cash" not in parsed_bt["execution"]

    bt_roundtrip_path = tmp_path / "exported_backtest.yaml"
    bt_roundtrip_path.write_text(
        _yaml.safe_dump(
            {
                "dataset": parsed_bt["dataset"],
                "signal_bridge": parsed_bt["signal_bridge"],
                "timeline": parsed_bt["timeline"],
                "capital": parsed_bt["capital"],
                "portfolio": {
                    "mode": "quantile",
                    "top_quantile": 0.1,
                    "max_single_weight": 0.03,
                },
                "execution": parsed_bt["execution"],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    bt_roundtrip = load_stock_backtest_config(bt_roundtrip_path, root=tmp_path)
    assert bt_roundtrip.execution.reserve_cash == pytest.approx(0.9)

    # 5b. Stage 2 Probe API AST dependencies schema check (variables & functions)
    r_probe = client.post(
        "/api/stocks/probe",
        json={
            "name": "probe_ast_check",
            "factor_type": "expression",
            "expression": "-ts_sum(c2c_ret, 5)",
            "postprocess": ["indNeut:sector"],
        },
    )
    assert r_probe.status_code == 200
    probe_json = r_probe.json()
    assert any(v.get("name") == "c2c_ret" for v in probe_json["dependencies"]["variables"])
    assert "ts_sum" in probe_json["dependencies"]["functions"]
    assert any(
        v.get("name") == "sector"
        for v in (probe_json.get("postprocess_dependencies") or {}).get("variables", [])
    )

    # 6. BUG-07, BUG-09, BUG-10, BUG-11 + Probe AST / LP Cap / Export Hint + M4 双市场模块回归检查
    fdir = resolve_frontend_dir()
    html = (fdir / "index.html").read_text(encoding="utf-8")
    css = (fdir / "styles" / "editorial.css").read_text(encoding="utf-8")
    js_all = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((fdir / "closed_loop").glob("*.js"))
    )
    bundle = "\n".join([html, css, js_all])

    assert 'id="btnDownloadCsv" href="#" download="daily_equity.csv"' in html
    assert "top: 64px;" in css
    assert "toast-close" in bundle
    assert 'id="btnVerifyPanels"' in html
    assert 'id="cashModeSelect"' in html
    assert 'id="postab-custom"' in html
    assert 'id="optModeSelect"' in html
    assert 'id="hysteresisBandInput"' in html
    assert "backtest/start" in js_all
    assert 'id="customStrategyConfigStatus"' in html
    assert "validateCustomStrategyConfigJson" in bundle
    assert 'id="feeCardAsymmetric"' in html
    assert 'id="feeCardFlat"' in html
    assert "selectFeeMode" in bundle
    assert "deps.variables" in js_all
    assert "deps.functions" in js_all
    assert 'id="lpCapAdviceBanner"' in html
    assert "applyLpRecommendedCap" in bundle
    assert 'id="exportCashSemanticsHint"' in html

    # M4 双市场与 4 项修复专项锚点
    assert 'id="mktBtn-stocks"' in html
    assert 'id="mktBtn-futures"' in html
    assert "switchMarket" in bundle
    assert "EventSource" in js_all
    assert "formatProbeDependencies" in js_all
    assert "initialPid" in js_all and "PID=" in js_all
    assert 'id="lpSolveRiskBadge"' in html
    assert 'id="lpBacktestRiskBadge"' in html
    assert "0.12" in js_all
    assert 'id="futVersionSelect"' in html
    assert 'id="futSectorsContainer"' in html
    assert 'id="futExecClockSelect"' in html
    assert 'id="futSymbolContribCard"' in html

    # 7. Export custom strategy params & --mode custom_strategy CLI parity
    custom_exp_payload = {
        **exp_payload,
        "positions": {
            "mode": "custom",
            "custom": {
                "strategy_class": "PatientRebalancer",
                "source_path": "local_backtest/strategy.py",
                "code": custom_code,
                "config": {
                    "h_max": 0.00625,
                    "tvr": 0.5,
                    "mode": "horizon",
                    "buy_hurdle": True,
                },
            },
        },
    }
    r_cexp = client.post("/api/stocks/closed-loop/export", json=custom_exp_payload)
    assert r_cexp.status_code == 200
    cexp = r_cexp.json()
    assert "mode: custom_strategy" in cexp["backtest_yaml"]
    assert "h_max: 0.00625" in cexp["backtest_yaml"]
    assert "buy_hurdle: true" in cexp["backtest_yaml"]
    assert "--mode custom_strategy" in cexp["cli_command"]
    assert '--strategy-file "local_backtest/strategy.py"' in cexp["cli_command"]
    assert '--strategy-class "PatientRebalancer"' in cexp["cli_command"]
    assert "--strategy-config" in cexp["cli_command"]

    # 8. Stage 6 report.html must be A-share localized (no futures terms) + exact blocked_orders sum
    r_rep = client.get(bt_res["reportUrl"])
    assert r_rep.status_code == 200
    assert "期货标准风格" not in r_rep.text
    assert "换月展期摩擦" not in r_rep.text
    assert "A 股 Barra CNE5 风格" in r_rep.text or "A 股量化" in r_rep.text
    es = bt_res["execStats"]
    assert es["blockedTotal"] == es["blockedT1"] + es["blockedLimit"] + es["blockedSusp"]


def test_compat_shim_and_cli_custom_strategy(tmp_path: Path) -> None:
    """验证无 pandas 环境下 _CompatSeries/_CompatDataFrame 常用量化方法与 run_stocks_backtest --mode custom_strategy CLI 闭环。"""
    import importlib.util
    import json

    import numpy as np
    from factorlib.markets.stocks.custom_strategy import _CompatDataFrame, _CompatSeries

    s = _CompatSeries([10.0, np.nan, 30.0, 20.0, 50.0], index=["A", "B", "C", "D", "E"])
    assert len(s.dropna()) == 4
    assert s.sort_values(ascending=False).head(2).index.to_list() == ["E", "C"]
    assert s.nlargest(2).index.to_list() == ["E", "C"]
    assert s.nsmallest(1).index.to_list() == ["A"]
    assert np.isclose(s.shift(1).to_numpy()[2], np.nan, equal_nan=True)
    assert np.isclose(s.shift(1).to_numpy()[3], 30.0)
    assert np.isclose(s.rolling(2, min_periods=1).mean().to_numpy()[3], 25.0)
    assert np.isclose(s.rolling(3, min_periods=2).quantile(0.5).to_numpy()[4], 30.0)
    assert np.isclose(s.diff().to_numpy()[3], -10.0)

    df = _CompatDataFrame([[1.0, 2.0], [2.0, 4.0], [4.0, 8.0]], columns=["X", "Y"])
    assert np.isclose(df.pct_change().iloc[1, 0], 1.0)
    assert np.isclose(df.rolling(2).mean().iloc[2, 1], 6.0)

    strat_file = tmp_path / "my_strat.py"
    strat_file.write_text(
        """
import numpy as np
import pandas as pd
from factorsim.pcmaster.StrategyBase import StrategyBase

class RollingShimStrategy(StrategyBase):
    def generate_positions(self, signals, last_hold):
        cap = float(self.config.get("h_max", 0.25))
        s = pd.Series(signals).replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) == 0:
            return pd.Series(0.0, index=signals.index)
        close_df = self.dataloader.get_close(5)
        vol = close_df.pct_change().std(axis=0).reindex(s.index) if hasattr(close_df.pct_change().std(axis=0), "reindex") else None
        top = s.nlargest(max(1, min(6, len(s))))
        w = pd.Series(0.0, index=signals.index)
        w[signals.index.isin(top.index)] = 1.0 / float(len(top))
        if vol is not None:
            w = w.clip(upper=cap)
        return w / max(float(w.sum()), 1e-12)
""",
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_stocks_backtest.py"
    spec = importlib.util.spec_from_file_location("run_stocks_backtest_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_dir = tmp_path / "cli_out"
    rc = mod.main(
        [
            "--synthetic",
            "--mode",
            "custom_strategy",
            "--strategy-file",
            str(strat_file),
            "--strategy-class",
            "RollingShimStrategy",
            "--strategy-config",
            '{"h_max": 0.25}',
            "--invest-ratio",
            "0.9",
            "--output-dir",
            str(out_dir),
        ],
        root_dir=Path(__file__).resolve().parents[2],
    )
    assert rc == 0
    metrics_obj = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_obj["reserve_cash"] == 0.9
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "metrics.json").is_file()
    report_txt = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "A 股 Barra CNE5 风格" in report_txt
    assert "期货标准风格" not in report_txt


def test_stage2_probe_lockbox_scorecard_and_isolation(tmp_path: Path) -> None:
    """验证双市场 Stage 2 Probe 锁箱极速评分卡、Spanning 正交准入与 Lockbox 严格隔离。"""
    import numpy as np

    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_scorecard.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="futures",
    )
    client = TestClient(create_app(svc))

    # 1. 期货 CS & TS 评分卡（初始无基线因子）
    r_fut_cs = client.post(
        "/api/futures/probe",
        json={
            "name": "sc_carry",
            "factor_type": "expression",
            "expression": "cs_zscore(ry_ann)",
            "postprocess": [],
            "horizon": 5,
            "strategy_style": "cs",
            "include_scorecard": True,
        },
    )
    assert r_fut_cs.status_code == 200
    sc_cs = r_fut_cs.json()["scorecard"]
    assert sc_cs["lockbox_hidden"] is True
    assert sc_cs["verdict"] in ("PASS", "WARN", "FAIL")
    assert sc_cs["spanning"]["status"] == "no_baseline"
    assert sc_cs["train"]["n_days"] > 0 and sc_cs["valid"]["n_days"] > 0
    assert sc_cs["valid"]["idio_rank_ic"] is not None

    r_fut_ts = client.post(
        "/api/futures/probe",
        json={
            "name": "sc_cta",
            "factor_type": "expression",
            "expression": "ts_mean(ts_delta(close, 5), 10)",
            "postprocess": [],
            "horizon": 5,
            "strategy_style": "ts",
            "include_scorecard": True,
        },
    )
    assert r_fut_ts.status_code == 200
    sc_ts = r_fut_ts.json()["scorecard"]
    assert sc_ts["strategy_style"] == "ts"
    assert "ts_metrics" in sc_ts["valid"]
    assert "direction_win_rate" in sc_ts["valid"]["ts_metrics"]

    # 2. A 股 Probe 评分卡
    r_stk = client.post(
        "/api/stocks/probe",
        json={
            "name": "sc_stk_rev",
            "factor_type": "expression",
            "expression": "-ts_sum(c2c_ret, 5)",
            "postprocess": [{"op": "baseUniMask"}, {"op": "zScore"}],
            "horizon": 5,
            "include_scorecard": True,
        },
    )
    assert r_stk.status_code == 200
    sc_stk = r_stk.json()["scorecard"]
    assert sc_stk["lockbox_hidden"] is True
    assert sc_stk["verdict"] in ("PASS", "WARN", "FAIL")
    assert sc_stk["valid"]["n_days"] > 0

    # 3. 写入一条 accepted 基线因子后触发 Rust Spanning 正交检定
    r_draft = client.post(
        "/api/futures/factors/draft",
        json={
            "name": "base_mom5",
            "factor_type": "expression",
            "expression": "ts_delta(close, 5) / delay(close, 5)",
            "postprocess": [],
        },
    )
    assert r_draft.status_code == 200
    base_fid = int(r_draft.json()["factor_id"])
    svc.registry.update_factor_status(base_fid, "accepted")

    r_fut_span = client.post(
        "/api/futures/probe",
        json={
            "name": "sc_carry_span",
            "factor_type": "expression",
            "expression": "cs_zscore(ry_ann)",
            "postprocess": [],
            "horizon": 5,
            "strategy_style": "cs",
            "include_scorecard": True,
        },
    )
    assert r_fut_span.status_code == 200
    sc_before = r_fut_span.json()["scorecard"]
    assert sc_before["spanning"]["status"] == "ok"
    assert sc_before["spanning"]["n_lib_factors"] == 1
    assert np.isfinite(sc_before["spanning"]["max_corr"])
    assert np.isfinite(sc_before["spanning"]["t_stat_adj"])

    # 4. 锁箱隔离摄动证明：篡改 Lockbox 尾部 [valid_end_excl:] 的价格与标签，Train/Valid/Spanning 必须 0 变化
    fut_panel = svc._ensure_market_loaded("futures")
    splits = svc._resolve_lockbox_splits(fut_panel.dates, "futures")
    v_end = int(splits["valid_end_excl"])
    assert v_end < fut_panel.T

    close_mut = np.array(fut_panel.fields["close"], copy=True)
    close_mut[v_end:, :] *= 500.0
    close_mut.flags.writeable = False
    fut_panel.fields["close"] = close_mut

    y5_mut = np.array(fut_panel.labels["y_5"], copy=True)
    y5_mut[v_end:, :] = -0.95
    y5_mut.flags.writeable = False
    fut_panel.labels["y_5"] = y5_mut

    svc._probe_eval_panel_cache.clear()
    svc._probe_idio_label_cache.clear()
    svc._probe_lib_cache.clear()

    r_fut_after = client.post(
        "/api/futures/probe",
        json={
            "name": "sc_carry_span",
            "factor_type": "expression",
            "expression": "cs_zscore(ry_ann)",
            "postprocess": [],
            "horizon": 5,
            "strategy_style": "cs",
            "include_scorecard": True,
        },
    )
    assert r_fut_after.status_code == 200
    sc_after = r_fut_after.json()["scorecard"]
    assert sc_after["train"] == sc_before["train"]
    assert sc_after["valid"] == sc_before["valid"]
    assert sc_after["spanning"] == sc_before["spanning"]
    assert sc_after["verdict"] == sc_before["verdict"]
