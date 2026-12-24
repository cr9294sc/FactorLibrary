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
    ),
    "factor": ("catalog", "probe", "init-seeds", "register-pool"),
    "train": ("gp", "ml", "dl", "pipeline"),
    "backtest": ("futures", "stocks"),
    "audit": ("overfitting",),
    "research": ("stocks", "futures"),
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


@pytest.mark.parametrize("argv", [("unknown",), ("data", "unknown"), ("audit", "overfitting")])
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
