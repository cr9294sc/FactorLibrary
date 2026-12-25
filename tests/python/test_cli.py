"""FactorLibrary CLI contract and small synthetic-path tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from factorlib.cli import main as cli_main
from factorlib.cli import research
from factorlib.markets.stocks import download_rq

CLI = shutil.which("factorlib") or str(Path(__file__).parents[2] / ".venv/bin/factorlib")
DOMAINS = {
    "data": (
        "build-futures",
        "build-stocks-rq",
        "build-stocks-barra",
        "build-member-ext",
        "download-rq",
        "audit",
        "validate",
        "build-anon400",
    ),
    "factor": ("catalog", "probe", "init-seeds", "register-pool", "xray", "decode"),
    "train": ("gp", "ml", "dl", "pipeline", "ridge-highdim"),
    "backtest": ("futures", "stocks"),
    "audit": ("overfitting",),
    "research": ("stocks", "futures", "anon400"),
}


GOLDEN = "Volume_Price_2_H5_2"
HELP_PATHS = [
    "",
    *DOMAINS,
    *(f"{domain} {leaf}" for domain, leaves in DOMAINS.items() for leaf in leaves),
]


@pytest.mark.parametrize("path", HELP_PATHS)
def test_help(path: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main([*path.split(), "--help"])
    assert exc.value.code == 0
    assert f"factorlib {path}".strip() in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv", [("unknown",), ("data", "unknown"), ("audit", "overfitting"), ("research", "anon400")]
)
def test_invalid_arguments(argv: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(argv)
    assert exc.value.code == 2
    assert "factorlib" in capsys.readouterr().err


def test_executable_outside_repository(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    for options in (
        ["--help"],
        ["--root", str(root), "data", "build-futures", "--synthetic", "--output-dir", "v1"],
    ):
        result = subprocess.run(
            [CLI, *options], cwd=tmp_path, capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout
    assert (root / "v1/meta.json").is_file()


@pytest.mark.parametrize(
    ("command", "market", "version"),
    [("build-futures", "futures", "v1"), ("build-stocks-rq", "stocks", "rq")],
)
def test_validate_synthetic_panel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, market: str, version: str
) -> None:
    data = ["--root", str(tmp_path), "data"]
    assert cli_main([*data, command, "--synthetic", "--output-dir", version]) == 0
    capsys.readouterr()
    validate = [*data, "validate", "--market", market, "--panel-dir", version, "--json"]
    assert cli_main(validate) == 0
    (panel,) = json.loads(capsys.readouterr().out)["panels"]
    assert panel["market"] == market
    assert panel["records"] > 0
    meta = tmp_path / version / "meta.json"
    payload = json.loads(meta.read_text(encoding="utf-8"))
    payload["panel_version"] = "corrupt"
    meta.write_text(json.dumps(payload), encoding="utf-8")
    assert cli_main(validate) != 0
    assert "版本不匹配" in json.loads(capsys.readouterr().out)["panels"][0]["error"]


def test_download_rq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    download = Mock(return_value=0)
    monkeypatch.setattr(download_rq, "run_download_rq", download)
    options = ["--raw-dir", "raw", "--start-year", "2023", "--include-bjse"]
    assert cli_main(["--root", str(tmp_path), "data", "download-rq", *options]) == 0
    download.assert_called_once_with(options, root=tmp_path.resolve())


def test_probe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    probe = ["--root", str(tmp_path), "factor", "probe"]
    assert cli_main([*probe, "--list-fixtures"]) == 0
    assert GOLDEN in json.loads(capsys.readouterr().out)["fixtures"]
    assert cli_main([*probe, "--fixture", GOLDEN, "--synthetic"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_seed_catalog(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    factor = ["--root", str(tmp_path), "factor"]
    assert cli_main([*factor, "init-seeds", "--synthetic"]) == 0
    capsys.readouterr()
    assert cli_main([*factor, "catalog", "--db", "data/registry/synthetic.sqlite"]) == 0
    factors = json.loads(capsys.readouterr().out)
    assert factors
    assert all(f["source"] == "seed" for f in factors)


@pytest.mark.parametrize(
    "options",
    [
        ("futures",),
        ("stocks", "--profile", "quantile"),
        ("stocks", "--profile", "quantile", "--fixture", GOLDEN),
    ],
)
def test_synthetic_backtest(tmp_path: Path, options: tuple[str, ...]) -> None:
    if options[0] == "stocks":
        configs = tmp_path / "configs/stocks"
        configs.mkdir(parents=True)
        (configs / "backtest.yaml").write_text(
            "portfolio: {mode: quantile}\nprofiles: {quantile: {}}\n", encoding="utf-8"
        )
        (configs / "fees.yaml").write_text("{}\n", encoding="utf-8")
    assert (
        cli_main(
            ["--root", str(tmp_path), "backtest", *options, "--synthetic", "--output-dir", "bt"]
        )
        == 0
    )
    metrics = json.loads((tmp_path / "bt/metrics.json").read_text(encoding="utf-8"))
    assert metrics
    assert (tmp_path / "bt/daily_equity.csv").stat().st_size > 0
    if options[0] == "stocks":
        assert metrics["profile"] == metrics["portfolio_mode"] == "quantile"


def test_overfitting_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    returns = np.random.default_rng(3).normal(0, 0.01, (80, 4))
    np.savetxt(tmp_path / "returns.csv", returns, delimiter=",", header="a,b,c,d", comments="")
    assert (
        cli_main(
            [
                "--root",
                str(tmp_path),
                "audit",
                "overfitting",
                "--returns-csv",
                "returns.csv",
                "--n-splits",
                "4",
                "--output-dir",
                "reports",
                "--json",
            ]
        )
        == 0
    )
    out = tmp_path / "reports"
    assert json.loads((out / "audit.json").read_text(encoding="utf-8")) == json.loads(
        capsys.readouterr().out
    )
    for ext in ("md", "html"):
        assert "PBO" in (out / f"audit.{ext}").read_text(encoding="utf-8")


@pytest.mark.parametrize(("market", "step"), [("stocks", "a1"), ("futures", "f_exp3")])
def test_research_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, market: str, step: str
) -> None:
    stocks = Mock(return_value=0)
    futures = Mock(return_value=0)
    monkeypatch.setattr(research.stocks_suite, "run_stocks_suite_cli", stocks)
    monkeypatch.setattr(research.futures_suite, "run_futures_suite_cli", futures)
    options = ["--out-dir", "out", "--report-md", "report.md", "--step", step]
    if market == "stocks":
        options.extend(["--skip-gp", "--device", "cpu"])
    assert cli_main(["--root", str(tmp_path), "research", market, *options]) == 0
    expected, other = (stocks, futures) if market == "stocks" else (futures, stocks)
    expected.assert_called_once_with(options, root=tmp_path.resolve())
    other.assert_not_called()


def test_anon400_cli_synthetic_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root_args = ["--root", str(tmp_path)]

    # 1. data build-anon400
    assert (
        cli_main([*root_args, "data", "build-anon400", "--synthetic", "--output-dir", "cube_out"])
        == 0
    )
    cube_out = json.loads(capsys.readouterr().out)
    assert cube_out["exit_status"] == "completed"
    assert cube_out["shape"] == [4, 6, 12]
    assert (tmp_path / "cube_out/meta.json").is_file()

    # 2. factor xray
    assert (
        cli_main(
            [
                *root_args,
                "factor",
                "xray",
                "--synthetic",
                "--output",
                "xray_out/anon400_xray.parquet",
            ]
        )
        == 0
    )
    xray_out = json.loads(capsys.readouterr().out)
    assert xray_out["exit_status"] == "completed"
    assert xray_out["wrote_formal_registry"] is False
    assert (tmp_path / "xray_out/anon400_xray.parquet").is_file()
    assert (tmp_path / "xray_out/manifest.json").is_file()

    # 3. factor decode
    assert (
        cli_main(
            [
                *root_args,
                "factor",
                "decode",
                "--synthetic",
                "--min-candidates",
                "250",
                "--output-dir",
                "decode_out",
            ]
        )
        == 0
    )
    decode_out = json.loads(capsys.readouterr().out)
    assert decode_out["exit_status"] == "completed"
    assert decode_out["wrote_formal_registry"] is False
    assert decode_out["params"]["dictionary_effective_count"] >= 250
    assert (tmp_path / "decode_out/anon400_decode.parquet").is_file()
    assert (tmp_path / "decode_out/manifest.json").is_file()

    # 4. train ridge-highdim
    assert (
        cli_main(
            [
                *root_args,
                "train",
                "ridge-highdim",
                "--synthetic",
                "--target-label",
                "y_5",
                "--alphas",
                "1.0,10.0",
                "--output-dir",
                "ridge_out",
            ]
        )
        == 0
    )
    ridge_out = json.loads(capsys.readouterr().out)
    assert ridge_out["exit_status"] == "completed"
    assert ridge_out["wrote_formal_registry"] is False
    assert (tmp_path / "ridge_out/metadata.json").is_file()
    assert (tmp_path / "ridge_out/ridge_weights.npz").is_file()

    # 5. research anon400 --exp 1|2|3|4
    for exp_id in ("1", "2", "3", "4"):
        assert (
            cli_main(
                [
                    *root_args,
                    "research",
                    "anon400",
                    "--exp",
                    exp_id,
                    "--synthetic",
                    "--device",
                    "cpu",
                    "--out-dir",
                    "research_out",
                ]
            )
            == 0
        )
        res_out = json.loads(capsys.readouterr().out)
        assert res_out["experiment"] == f"exp{exp_id}"
        assert Path(res_out["manifest_path"]).is_file()
        if exp_id == "3":
            assert res_out["subtasks"]["3c_capacity"]["status"] == "paused_insufficient_data"

    # 默认诊断模式绝不创建或写入正式注册库
    assert not (tmp_path / "data/registry/factors.sqlite").exists()


@pytest.mark.parametrize("feature_group", ["whitebox", "fused"])
def test_ridge_highdim_rejects_whitebox_or_fused_without_rq_panel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], feature_group: str
) -> None:
    rc = cli_main(
        [
            "--root",
            str(tmp_path),
            "train",
            "ridge-highdim",
            "--feature-group",
            feature_group,
            "--output-dir",
            "ridge_err",
        ]
    )
    assert rc == 1
    assert "--rq-panel" in capsys.readouterr().err


def test_pure_cpu_anon400_cli_commands_do_not_import_torch(tmp_path: Path) -> None:
    import sys

    script = (
        "import sys; from pathlib import Path; from factorlib.cli import main; "
        f"root = Path({str(tmp_path)!r}); "
        "assert main(['--root', str(root), 'data', 'build-anon400', '--synthetic', '--output-dir', 'c']) == 0; "
        "assert main(['--root', str(root), 'factor', 'xray', '--synthetic', '--output', 'x/xray.parquet']) == 0; "
        "assert main(['--root', str(root), 'factor', 'decode', '--synthetic', '--min-candidates', '250', '--output-dir', 'd']) == 0; "
        "assert 'torch' not in sys.modules, 'torch should not be imported by pure-CPU commands'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_research_anon400_cli_flags_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """GAP-01/02/03: 验证 research anon400 新 CLI 参数暴露、默认值与完整转发。"""
    with pytest.raises(SystemExit) as exc:
        cli_main(["research", "anon400", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in (
        "--dev-end-date",
        "--holdout-start-date",
        "--raw-anon-dir",
        "--whitebox-snapshot",
        "--rq-panel",
        "--barra-panel",
        "--index-bar",
        "benchmark/index_bar_1d.parquet",
    ):
        assert flag in help_text

    mock_cli = Mock(return_value=0)
    monkeypatch.setattr(research.anon400_suite, "run_anon400_suite_cli", mock_cli)
    rc = cli_main(
        [
            "--root",
            str(tmp_path),
            "research",
            "anon400",
            "--exp",
            "4",
            "--dev-end-date",
            "2021-12-31",
            "--holdout-start-date",
            "2025-01-02",
            "--raw-anon-dir",
            "raw_anon",
            "--whitebox-snapshot",
            "wb.json",
            "--rq-panel",
            "rq_v2",
            "--barra-panel",
            "barra_v2",
            "--index-bar",
            "idx.parquet",
        ]
    )
    assert rc == 0
    mock_cli.assert_called_once()
    forwarded_argv, kwargs = mock_cli.call_args
    argv_list = forwarded_argv[0]
    assert kwargs["root"] == tmp_path.resolve()
    for pair in (
        ("--exp", "4"),
        ("--dev-end-date", "2021-12-31"),
        ("--holdout-start-date", "2025-01-02"),
        ("--raw-anon-dir", "raw_anon"),
        ("--whitebox-snapshot", "wb.json"),
        ("--rq-panel", "rq_v2"),
        ("--barra-panel", "barra_v2"),
        ("--index-bar", "idx.parquet"),
    ):
        idx = argv_list.index(pair[0])
        assert argv_list[idx + 1] == pair[1]
