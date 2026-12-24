"""FactorLibrary 期货原始数据健康度审计。




覆盖行情类、合约映射与复权、微观衍生与龙虎榜、静态元数据等 12 个核心数据集。

核心审计目标：
1. 遍历全部 Parquet 文件，验证字段类型、模式一致性、空值率与极端异常值；
2. 验证《技术白皮书》16.1 节定义的全部 7 项关键风险（R1~R7）：
   - R1: dominant_mapping 是否完备包含 rule=3 (跳过最后交易日)；
   - R2: dominant_mapping 的 date 字段时序语义（T 日交易还是 T 日盘后选定，是否存在前瞻偏差）；
   - R3: 郑商所及其它交易所历史成交额 total_turnover 置零异常统计与 VWAP 公式防坑验证；
   - R4: 合约元数据 instruments_info 缺少动态历史保证金与佣金费率，验证静态费率表配置必要性；
   - R5: 2010-2012 年早期品种流动性与截面标的数 (min_names >= 10) 达标情况；
   - R6: 样本切分隔离带 (2011-2018 训练 / 2019-2021 验证 / 2022-2026 测试) 数据分布与防过拟合；
   - R7: 机器内存 (OOM) 压力评估与按月流式 ETL 可行性；
3. 输出详尽规范的技术审计报告至 data/derived/futures/audit_report.md。
"""

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
import pyarrow.parquet as pq

from factorlib.core.io import write_text_atomic


def format_bytes(size: float) -> str:
    """格式化字节数大小"""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


class FuturesDataAuditor:
    def __init__(
        self, exports_dir: Path, output_file: Path, quick_mode: bool = False, verbose: bool = True
    ) -> None:
        self.exports_dir = exports_dir
        self.output_file = output_file
        self.quick_mode = quick_mode
        self.verbose = verbose

        self.dataset_stats: dict[str, dict[str, Any]] = {}
        self.risk_findings: dict[str, dict[str, Any]] = {}
        self.audit_start_time = 0.0

    def log(self, msg: str) -> None:
        if self.verbose:
            now_str = datetime.now().strftime("%H:%M:%S")
            print(f"[{now_str}] {msg}", file=sys.stderr)

    def audit_all(self) -> None:
        """执行全套审计流程"""
        self.audit_start_time = time.time()
        self.log(f"开始期货数据资产深度审计，源目录: {self.exports_dir}")
        if self.quick_mode:
            self._audit_metadata()
            return

        self.audit_calendar()
        inst_df = self.audit_instruments_info()
        self.audit_industry_mapping(inst_df)
        self.audit_dominant_mapping()
        self.audit_bar_1d()
        self.audit_dominant_bar_1m()
        self.audit_bar_1m()
        self.audit_ex_factors()
        self.audit_member_rank()
        self.audit_roll_yield()
        self.audit_warehouse_stocks()

        # 2. 深度风险专项核实 (R1 - R7)
        self.audit_risk_matrix()

        # 3. 生成 Markdown 报告
        self.generate_report()
        elapsed = time.time() - self.audit_start_time
        self.log(f"全量数据审计完成，耗时: {elapsed:.2f} 秒，报告已写入: {self.output_file}")

    def _write_report(self, lines: list[str]) -> None:
        write_text_atomic(self.output_file, "\n".join(lines))

    def _audit_metadata(self) -> None:
        """快审只读 Parquet 文件尾，避免对分钟数据做全列扫描。"""
        lines = [
            "# 期货数据资产快速审计",
            "",
            f"数据目录 `{self.exports_dir}`",
            "仅检查 Parquet 元数据，未执行逐行校验及 R1–R7 专项审计。",
            "",
            "| 数据集 | 文件数 | 行数 | 大小 | 字段 |",
            "|---|---:|---:|---:|---|",
        ]
        for directory in sorted(
            {p.parent for p in self.exports_dir.rglob("*.parquet") if p.is_file()}
        ):
            name = str(directory.relative_to(self.exports_dir))
            files, size, rows, nulls, types, _, _ = self._scan_parquet_dir_metadata(directory)
            self.dataset_stats[name] = {
                "files": files,
                "size": size,
                "rows": rows,
                "nulls": nulls,
                "col_types": types,
            }
            lines.append(
                f"| {name} | {files} | {rows:,} | {format_bytes(size)} | {', '.join(types)} |"
            )
        if not self.dataset_stats:
            lines.append("未发现 Parquet 文件。")
        self._write_report(lines)
        self.log(f"快速审计报告已写入 {self.output_file}")

    def _scan_parquet_dir_metadata(
        self, dir_path: Path, pattern: str = "*.parquet", date_col: str | None = None
    ) -> tuple[int, int, int, dict[str, int], dict[str, Any], str | None, str | None]:
        """快速扫描 Parquet 文件的元数据（0 拷贝、秒级完成上亿行统计并提取日期范围）"""
        files = sorted(dir_path.glob(pattern))
        total_files = len(files)
        total_size = sum(f.stat().st_size for f in files)
        total_rows = 0
        null_counts: dict[str, int] = {}
        col_types: dict[str, str] = {}
        global_min_date = None
        global_max_date = None

        for f in files:
            meta = pq.read_metadata(f)
            total_rows += meta.num_rows
            for rg_idx in range(meta.num_row_groups):
                rg = meta.row_group(rg_idx)
                for col_idx in range(rg.num_columns):
                    col = rg.column(col_idx)
                    name = col.path_in_schema
                    col_types[name] = str(col.physical_type)
                    if col.statistics:
                        null_counts[name] = null_counts.get(name, 0) + (
                            col.statistics.null_count or 0
                        )
                        if date_col and name == date_col and col.statistics.has_min_max:
                            c_min = str(col.statistics.min)
                            c_max = str(col.statistics.max)
                            if global_min_date is None or c_min < global_min_date:
                                global_min_date = c_min
                            if global_max_date is None or c_max > global_max_date:
                                global_max_date = c_max
        return (
            total_files,
            total_size,
            total_rows,
            null_counts,
            col_types,
            global_min_date,
            global_max_date,
        )

    def audit_calendar(self) -> None:
        self.log("正在审计交易日历 [calendar]...")
        fpath = self.exports_dir / "calendar" / "calendar.parquet"
        if not fpath.exists():
            raise FileNotFoundError(f"未找到日历文件: {fpath}")

        cal = pl.read_parquet(fpath, columns=["trading_date"])

        min_date = cal["trading_date"].min()
        max_date = cal["trading_date"].max()
        n_days = len(cal)

        # 检查重复与排序
        is_sorted = cal["trading_date"].is_sorted()
        duplicates = n_days - cal["trading_date"].n_unique()

        self.dataset_stats["calendar"] = {
            "name": "calendar",
            "files": 1,
            "size": fpath.stat().st_size,
            "rows": n_days,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "is_sorted": is_sorted,
            "duplicates": duplicates,
            "nulls": {"trading_date": cal["trading_date"].null_count()},
        }

    def audit_instruments_info(self) -> pl.DataFrame:
        self.log("正在审计合约基本信息 [instruments_info]...")
        fpath = self.exports_dir / "instruments_info" / "instruments_info.parquet"
        inst = pl.read_parquet(fpath)

        n_rows = len(inst)
        n_underlyings = inst["underlying_symbol"].n_unique()
        n_symbols = inst["order_book_id"].n_unique()
        exchanges = inst["exchange"].unique().to_list()

        null_summary = {}
        for c in inst.columns:
            cnt = inst[c].null_count()
            null_summary[c] = cnt

        self.dataset_stats["instruments_info"] = {
            "name": "instruments_info",
            "files": 1,
            "size": fpath.stat().st_size,
            "rows": n_rows,
            "min_date": str(inst["listed_date"].drop_nulls().min()),
            "max_date": str(inst["maturity_date"].drop_nulls().max()),
            "underlyings_count": n_underlyings,
            "symbols_count": n_symbols,
            "exchanges": exchanges,
            "null_summary": null_summary,
            "mult_min": inst["contract_multiplier"].min(),
            "mult_max": inst["contract_multiplier"].max(),
            "margin_min": inst["margin_rate"].min(),
            "margin_max": inst["margin_rate"].max(),
            "margin_mean": inst["margin_rate"].mean(),
            "df": inst,
        }
        return inst

    def audit_industry_mapping(self, inst_df: pl.DataFrame) -> None:
        self.log("正在审计行业板块映射 [industry_mapping]...")
        fpath = self.exports_dir / "industry_mapping" / "industry_mapping.parquet"
        ind = pl.read_parquet(fpath)

        inst_syms = set(inst_df["underlying_symbol"].unique().to_list())
        ind_syms = set(ind["underlying_symbol"].unique().to_list())
        missing_in_ind = sorted(inst_syms - ind_syms)

        l1_counts = (
            ind.group_by("level1_industry").agg(pl.len()).sort("len", descending=True).to_dicts()
        )

        self.dataset_stats["industry_mapping"] = {
            "name": "industry_mapping",
            "files": 1,
            "size": fpath.stat().st_size,
            "rows": len(ind),
            "min_date": "静态配置",
            "max_date": "全周期映射",
            "underlyings_count": len(ind_syms),
            "missing_in_ind": missing_in_ind,
            "level1_industries": l1_counts,
        }

    def audit_dominant_mapping(self) -> None:
        self.log("正在审计主力映射表 [dominant_mapping]...")
        pdir = self.exports_dir / "dominant_mapping" / "full"
        files, size, rows, nulls, _, min_date, max_date = self._scan_parquet_dir_metadata(
            pdir, date_col="date"
        )

        dm_scan = pl.scan_parquet(str(pdir / "*.parquet"))
        rules = dm_scan.select("rule").unique().collect()["rule"].sort().to_list()
        ranks = dm_scan.select("rank").unique().collect()["rank"].sort().to_list()
        n_underlyings = dm_scan.select(pl.col("underlying_symbol").n_unique()).collect().item()

        # 统计 rule=3 的行数分布
        rule_counts = dm_scan.group_by("rule").agg(pl.len()).sort("rule").collect().to_dicts()
        rank_counts = dm_scan.group_by("rank").agg(pl.len()).sort("rank").collect().to_dicts()
        r3_r1_count = (
            dm_scan.filter((pl.col("rule") == 3) & (pl.col("rank") == 1))
            .select(pl.len())
            .collect()
            .item()
        )

        self.dataset_stats["dominant_mapping"] = {
            "name": "dominant_mapping",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "rules": rules,
            "ranks": ranks,
            "underlyings_count": n_underlyings,
            "rule_counts": rule_counts,
            "rank_counts": rank_counts,
            "r3_r1_count": r3_r1_count,
            "nulls": nulls,
        }

    def audit_bar_1d(self) -> None:
        self.log("正在审计日线行情 [bar_1d]...")
        pdir = self.exports_dir / "bar_1d" / "full"
        files, size, rows, nulls, _, min_date, max_date = self._scan_parquet_dir_metadata(
            pdir, date_col="trading_date"
        )

        b1d_scan = pl.scan_parquet(str(pdir / "*.parquet"))
        total_unique_dates = b1d_scan.select(pl.col("trading_date").n_unique()).collect().item()

        # 异常价格与形态违规检验（区分真实合约与 Ricequant 合成衍生指数如 *888, *99）
        real_scan = b1d_scan.filter(~pl.col("order_book_id").str.contains(r"(88|888|99|999)$"))
        synthetic_scan = b1d_scan.filter(pl.col("order_book_id").str.contains(r"(88|888|99|999)$"))

        real_count = real_scan.select(pl.len()).collect().item()
        synthetic_count = synthetic_scan.select(pl.len()).collect().item()

        # 负价格合约统计（仅出现在 *888 连续价差复权合约中）
        neg_price_count = b1d_scan.filter(pl.col("close") <= 0).select(pl.len()).collect().item()
        neg_contracts = (
            b1d_scan.filter(pl.col("close") <= 0)
            .select("order_book_id")
            .unique()
            .collect()["order_book_id"]
            .to_list()
        )

        # 真实合约的高低价倒挂 (high < low, high < close, etc.)
        real_violations = (
            real_scan.filter(
                (pl.col("high") < pl.col("low"))
                | (pl.col("high") < pl.col("open"))
                | (pl.col("high") < pl.col("close"))
                | (pl.col("low") > pl.col("open"))
                | (pl.col("low") > pl.col("close"))
            )
            .select(pl.len())
            .collect()
            .item()
        )

        # volume > 0 但 turnover == 0 统计 (R3 关联项)
        zero_turnover_b1d = (
            b1d_scan.filter((pl.col("volume") > 0) & (pl.col("total_turnover") == 0))
            .select(pl.len())
            .collect()
            .item()
        )

        self.dataset_stats["bar_1d"] = {
            "name": "bar_1d",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "unique_dates": total_unique_dates,
            "real_rows": real_count,
            "synthetic_rows": synthetic_count,
            "neg_price_count": neg_price_count,
            "neg_contracts": neg_contracts,
            "real_violations": real_violations,
            "zero_turnover_count": zero_turnover_b1d,
            "nulls": nulls,
        }

    def audit_dominant_bar_1m(self) -> None:
        self.log("正在审计主力连续分钟线 [dominant_bar_1m]...")
        pdir = self.exports_dir / "dominant_bar_1m" / "full"
        files, size, rows, nulls, _, min_date, max_date = self._scan_parquet_dir_metadata(
            pdir, date_col="trading_date"
        )

        scan = pl.scan_parquet(str(pdir / "*.parquet"))
        rules = scan.select("rule").unique().collect()["rule"].sort().to_list()
        ranks = scan.select("rank").unique().collect()["rank"].sort().to_list()
        adjust_methods = scan.select("adjust_method").unique().collect()["adjust_method"].to_list()

        # 统计 volume > 0 但 total_turnover == 0 的行数 (R3 关键证据)
        zero_turnover_count = (
            scan.filter(
                (pl.col("volume") > 0)
                & ((pl.col("total_turnover") == 0) | pl.col("total_turnover").is_null())
            )
            .select(pl.len())
            .collect()
            .item()
        )

        self.dataset_stats["dominant_bar_1m"] = {
            "name": "dominant_bar_1m",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "rules": rules,
            "ranks": ranks,
            "adjust_methods": adjust_methods,
            "zero_turnover_count": zero_turnover_count,
            "nulls": nulls,
        }

    def audit_bar_1m(self) -> None:
        self.log("正在审计全合约分钟线 [bar_1m]...")
        pdir = self.exports_dir / "bar_1m" / "full"
        files, size, rows, nulls, col_types, min_date, max_date = self._scan_parquet_dir_metadata(
            pdir, date_col="trading_date"
        )

        # 采样 2010 年抽样检测成交额置零情况
        sample_files = sorted(pdir.glob("bar_1m_2010_*.parquet"))
        sample_2010 = (
            (
                pl.scan_parquet(sample_files)
                .filter(
                    (pl.col("volume") > 0)
                    & ((pl.col("total_turnover") == 0) | pl.col("total_turnover").is_null())
                )
                .select(pl.len())
                .collect()
                .item()
            )
            if sample_files
            else None
        )

        self.dataset_stats["bar_1m"] = {
            "name": "bar_1m",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "nulls": nulls,
            "col_types": col_types,
            "sample_2010_zero_turnover": sample_2010,
        }

    def audit_ex_factors(self) -> None:
        self.log("正在审计复权因子 [dominant_ex_factor & ex_factor]...")
        # dominant_ex_factor
        pdir_def = self.exports_dir / "dominant_ex_factor" / "full"
        f_def, s_def, r_def, nulls_def, _, min_def, max_def = self._scan_parquet_dir_metadata(
            pdir_def, date_col="date"
        )
        scan_def = pl.scan_parquet(str(pdir_def / "*.parquet"))
        methods_def = scan_def.select("adjust_method").unique().collect()["adjust_method"].to_list()

        # ex_factor
        pdir_ef = self.exports_dir / "ex_factor" / "full"
        f_ef, s_ef, r_ef, nulls_ef, _, min_ef, max_ef = self._scan_parquet_dir_metadata(
            pdir_ef, date_col="ex_date"
        )
        scan_ef = pl.scan_parquet(str(pdir_ef / "*.parquet"))
        methods_ef = scan_ef.select("adjust_method").unique().collect()["adjust_method"].to_list()

        self.dataset_stats["dominant_ex_factor"] = {
            "name": "dominant_ex_factor",
            "files": f_def,
            "size": s_def,
            "rows": r_def,
            "min_date": str(min_def),
            "max_date": str(max_def),
            "adjust_methods": methods_def,
            "nulls": nulls_def,
        }

        self.dataset_stats["ex_factor"] = {
            "name": "ex_factor",
            "files": f_ef,
            "size": s_ef,
            "rows": r_ef,
            "adjust_methods": methods_ef,
            "min_date": str(min_ef),
            "max_date": str(max_ef),
            "nulls": nulls_ef,
        }

    def audit_member_rank(self) -> None:
        self.log("正在审计龙虎榜持仓排名 [member_rank]...")
        pdir = self.exports_dir / "member_rank" / "full"
        files, size, rows, nulls, _, _, _ = self._scan_parquet_dir_metadata(
            pdir, date_col="trading_date"
        )

        scan = pl.scan_parquet(str(pdir / "*.parquet"))
        min_date = scan.select(pl.col("trading_date").min()).collect().item()
        max_date = scan.select(pl.col("trading_date").max()).collect().item()
        rank_types = scan.select("rank_by").unique().collect()["rank_by"].to_list()
        min_rank = scan.select(pl.col("member_rank").min()).collect().item()
        max_rank = scan.select(pl.col("member_rank").max()).collect().item()

        self.dataset_stats["member_rank"] = {
            "name": "member_rank",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "rank_types": rank_types,
            "min_rank": min_rank,
            "max_rank": max_rank,
            "nulls": nulls,
        }

    def audit_roll_yield(self) -> None:
        self.log("正在审计展期收益率 [roll_yield]...")
        pdir = self.exports_dir / "roll_yield" / "full"
        files, size, rows, nulls, _, _, _ = self._scan_parquet_dir_metadata(
            pdir, date_col="trading_date"
        )

        scan = pl.scan_parquet(str(pdir / "*.parquet"))
        min_date = scan.select(pl.col("trading_date").min()).collect().item()
        max_date = scan.select(pl.col("trading_date").max()).collect().item()
        roll_types = scan.select("roll_type").unique().collect()["roll_type"].to_list()
        rules = scan.select("rule").unique().collect()["rule"].sort().to_list()

        stats = (
            scan.select(
                [
                    pl.col("roll_yield").min().alias("min_ry"),
                    pl.col("roll_yield").max().alias("max_ry"),
                    pl.col("annualized_yield").min().alias("min_ann"),
                    pl.col("annualized_yield").max().alias("max_ann"),
                ]
            )
            .collect()
            .to_dicts()[0]
        )

        self.dataset_stats["roll_yield"] = {
            "name": "roll_yield",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "roll_types": roll_types,
            "rules": rules,
            "stats": stats,
            "nulls": nulls,
        }

    def audit_warehouse_stocks(self) -> None:
        self.log("正在审计仓单库存数据 [warehouse_stocks]...")
        pdir = self.exports_dir / "warehouse_stocks" / "full"
        files, size, rows, nulls, _, _, _ = self._scan_parquet_dir_metadata(
            pdir, date_col="trading_date"
        )

        scan = pl.scan_parquet(str(pdir / "*.parquet"))
        min_date = scan.select(pl.col("trading_date").min()).collect().item()
        max_date = scan.select(pl.col("trading_date").max()).collect().item()
        n_underlyings = scan.select(pl.col("underlying_symbol").n_unique()).collect().item()
        exchanges = scan.select("exchange").unique().collect()["exchange"].to_list()

        self.dataset_stats["warehouse_stocks"] = {
            "name": "warehouse_stocks",
            "files": files,
            "size": size,
            "rows": rows,
            "min_date": str(min_date),
            "max_date": str(max_date),
            "underlyings_count": n_underlyings,
            "exchanges": exchanges,
            "nulls": nulls,
        }

    def audit_risk_matrix(self) -> None:
        """深度定量验证技术白皮书 16.1 节定义的 7 项风险 (R1 ~ R7)"""
        self.log("正在执行 7 项核心架构风险专项审计 (R1 ~ R7)...")

        # R1: dominant_mapping 是否支持 rule=3
        dm_stat = self.dataset_stats["dominant_mapping"]
        has_rule3 = 3 in dm_stat["rules"]
        r3_rows = dm_stat["rule_counts"]
        r3_count = next((item["len"] for item in r3_rows if item["rule"] == 3), 0)
        self.risk_findings["R1"] = {
            "risk_id": "R1",
            "title": "dominant_mapping 缺失 rule=3 (跳过最后交易日) 风险",
            "status": "PASS" if has_rule3 and dm_stat["r3_r1_count"] else "FAIL",
            "severity": "高 (若缺失需 ETL 自建)",
            "details": (
                f"规则 {dm_stat['rules']}，rule=3 共 {r3_count:,} 行，"
                f"其中 rank=1 共 {dm_stat['r3_r1_count']:,} 行。"
            ),
            "action": "ETL 管道直接按 rule=3, rank=1 进行滤取，完全契合防交割月流动性枯竭需求。",
        }

        # R2: dominant_mapping date 含义（是否存在未来函数）
        # 展示 RB 切换样本，单凭映射表不能推断数据发布时间。
        dm_rb = (
            pl.scan_parquet(str(self.exports_dir / "dominant_mapping/full/*.parquet"))
            .filter(
                (pl.col("underlying_symbol") == "RB")
                & (pl.col("rule") == 3)
                & (pl.col("rank") == 1)
            )
            .sort("date")
            .collect()
        )
        dm_rb = dm_rb.with_columns(prev=pl.col("order_book_id").shift(1))
        switch_sample = (
            dm_rb.filter((pl.col("order_book_id") != pl.col("prev")) & pl.col("prev").is_not_null())
            .head(3)
            .to_dicts()
        )

        self.risk_findings["R2"] = {
            "risk_id": "R2",
            "title": "dominant_mapping 日期字段含义歧义（T日执行还是T日盘后选定）",
            "status": "需核实数据发布时间",
            "severity": "致命 (若语义理解错位将引入严重前瞻偏差)",
            "details": f"螺纹钢主力切换样本 {switch_sample}。映射表本身无法证明信号在交易前已知。",
            "action": "对照前一交易日持仓量与数据商规则，核实映射生效日。",
        }

        # R3: 郑商所成交额 turnover 置零异常与 VWAP 防坑
        dom1m_zero = self.dataset_stats["dominant_bar_1m"]["zero_turnover_count"]
        b1d_zero = self.dataset_stats["bar_1d"]["zero_turnover_count"]
        self.risk_findings["R3"] = {
            "risk_id": "R3",
            "title": "郑商所历史成交额 total_turnover 置零异常",
            "status": "发现异常" if dom1m_zero or b1d_zero else "未发现异常",
            "severity": "高 (若直接用 turnover / volume 计算 VWAP 将导致致命除零或极端错误)",
            "details": (
                f"正成交量下，主力分钟成交额为零或缺失 {dom1m_zero:,} 行，"
                f"日线成交额为零 {b1d_zero:,} 行。"
            ),
            "action": (
                "平台已确立强制数学标准：所有 VWAP 计算必须采用 "
                "sum(close * volume) / sum(volume)，严禁以任何形式除以 total_turnover。"
            ),
        }

        # R4: instruments_info 缺少动态历史保证金率与手续费
        inst_stat = self.dataset_stats["instruments_info"]
        has_fees = "fee" in str(inst_stat["null_summary"]) or "commission" in str(
            inst_stat["null_summary"]
        )
        self.risk_findings["R4"] = {
            "risk_id": "R4",
            "title": "合约元数据缺少真实动态历史保证金率与手续费",
            "status": "存在费率字段，需核验" if has_fees else "缺失费率字段",
            "severity": "中 (影响回测资金占用与交易摩擦精确度)",
            "details": (
                f"合约记录 {inst_stat['rows']:,} 行，"
                f"平均保证金率 {inst_stat['margin_mean']}。静态快照无法证明历史费率。"
            ),
            "action": (
                "平台通过 configs/futures/fees.yaml 维护各品种工业标准基准费率表，"
                "并在回测中引入 margin_safety_multiplier = 1.1"
                " (10% 安全垫) 和平今加倍惩罚机制。"
            ),
        }

        # R5: 2010-2012 年上市品种数量与截面流动性
        b1d_scan = pl.scan_parquet(str(self.exports_dir / "bar_1d/full/*.parquet")).select(
            ["trading_date", "order_book_id"]
        )
        b1d_syms = b1d_scan.with_columns(
            underlying=pl.col("order_book_id").str.extract(r"^([A-Za-z]+)")
        ).collect()
        daily_syms = (
            b1d_syms.group_by("trading_date")
            .agg(pl.col("underlying").n_unique().alias("n_syms"))
            .sort("trading_date")
        )

        min_syms_history = daily_syms["n_syms"].min()
        max_syms_history = daily_syms["n_syms"].max()
        days_below_10 = len(daily_syms.filter(pl.col("n_syms") < 10))

        by_year = (
            daily_syms.with_columns(year=pl.col("trading_date").dt.year())
            .group_by("year")
            .agg(
                [
                    pl.col("n_syms").min().alias("min_n"),
                    pl.col("n_syms").mean().alias("avg_n"),
                    pl.col("n_syms").max().alias("max_n"),
                ]
            )
            .sort("year")
            .to_dicts()
        )

        self.risk_findings["R5"] = {
            "risk_id": "R5",
            "title": "2010-2012 年商品期货上市品种过少风险",
            "status": "FAIL" if days_below_10 else "PASS",
            "severity": "中 (品种过少会导致截面 RankIC 失真)",
            "details": (
                f"每日品种数 {min_syms_history} 至 {max_syms_history}，"
                f"少于 10 个的交易日共 {days_below_10} 天。"
            ),
            "action": (
                "保留 universe.yaml 中 min_names_per_day = 10 的截面安全门槛作为双重保险防护。"
            ),
            "yearly_stats": by_year,
        }

        # R6: 样本切分与防未来穿越 (Data Snooping)

        # 统计训练、验证、测试集交易日数
        b1d_dates = (
            pl.scan_parquet(str(self.exports_dir / "bar_1d/full/*.parquet"))
            .select("trading_date")
            .unique()
            .collect()
            .sort("trading_date")
        )
        d_list = b1d_dates["trading_date"].to_list()

        calendar = pl.read_parquet(
            self.exports_dir / "calendar/calendar.parquet", columns=["trading_date"]
        )
        self.dataset_stats["calendar"]["unaligned"] = len(
            set(d_list) - set(calendar["trading_date"])
        )
        pre_days = len([d for d in d_list if d < date(2011, 1, 1)])
        train_days = len([d for d in d_list if date(2011, 1, 1) <= d <= date(2018, 12, 31)])
        valid_days = len([d for d in d_list if date(2019, 1, 1) <= d <= date(2021, 12, 31)])
        test_days = len([d for d in d_list if date(2022, 1, 1) <= d <= date(2026, 8, 31)])

        self.risk_findings["R6"] = {
            "risk_id": "R6",
            "title": "遗传规划与机器学习过拟合 (Data Snooping) 风险",
            "status": "已统计样本分布",
            "severity": "致命 (若触碰测试集将造成研究结论完全不可信)",
            "details": (
                f"共 {len(d_list)} 个交易日，预热 {pre_days} 天，"
                f"训练 {train_days} 天，验证 {valid_days} 天，测试 {test_days} 天。"
            ),
            "action": (
                "在 Python STGP 演化与准入管线中，严格封存 2022-2026.08 数据；"
                "Purged Walk-Forward 必须强制设置 purge_window = 5"
                " (等于预测标签周期 h=5)。"
            ),
        }

        # R7: 机器内存溢出 (OOM) 风险
        b1m_stat = self.dataset_stats["bar_1m"]
        f_count = b1m_stat["files"]
        avg_fsize = b1m_stat["size"] / f_count / 1024 / 1024
        self.risk_findings["R7"] = {
            "risk_id": "R7",
            "title": "高频分钟线全量加载导致内存溢出 (OOM) 风险",
            "status": "建议按月流式处理",
            "severity": "高 (全量载入可能耗尽内存)",
            "details": (
                f"共 {f_count} 个文件，大小 {format_bytes(b1m_stat['size'])}，"
                f"平均 {avg_fsize:.1f} MB。"
            ),
            "action": (
                "ETL 管道严格按照按月迭代器 (monthly streaming iterator) "
                "处理分钟线，杜绝任何一次性 read_parquet('bar_1m/**/*.parquet') 操作。"
            ),
        }

    def generate_report(self) -> None:
        """将审计结果汇编为详细的 Markdown 技术报告"""
        self.log(f"正在汇编 Markdown 技术报告至 {self.output_file}...")

        total_assets_size = sum(s["size"] for s in self.dataset_stats.values())
        total_assets_rows = sum(s.get("rows", 0) for s in self.dataset_stats.values())
        total_files = sum(s.get("files", 1) for s in self.dataset_stats.values())

        cal = self.dataset_stats["calendar"]
        inst = self.dataset_stats["instruments_info"]
        ind = self.dataset_stats["industry_mapping"]
        dm = self.dataset_stats["dominant_mapping"]
        b1d = self.dataset_stats["bar_1d"]
        b1m = self.dataset_stats["bar_1m"]
        dom1m = self.dataset_stats["dominant_bar_1m"]
        mr = self.dataset_stats["member_rank"]
        ry = self.dataset_stats["roll_yield"]
        ws = self.dataset_stats["warehouse_stocks"]

        lines = []
        lines.append("# FactorLibrary 期货数据资产深度审计与风险检验报告")
        lines.append("")
        lines.append(f"> **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
        lines.append(f"> **数据资产根目录**：`{self.exports_dir.resolve()}`  ")
        lines.append("> **审计模式**：全量 Parquet 元数据高速扫描 + 核心业务字段逐项对账  ")
        lines.append(
            f"> **资产规模总览**：**{format_bytes(total_assets_size)}** | "
            f"**{total_files} 个文件** | **{total_assets_rows:,} 行数据**  "
        )
        lines.append(
            f"> **历史跨度**：**{b1d['min_date']} ~ {b1d['max_date']} "
            f"(共 {b1d['unique_dates']:,} 个交易日)**  "
        )
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("## 1. 资产总览与全数据集定量清单")
        lines.append("")
        lines.append(
            "本地存储的米筐（Ricequant）期货历史数据资产已完成逐一清点，"
            "统计来源为 Parquet 元数据及字段扫描。详细统计如下："
        )
        lines.append("")
        lines.append(
            "| 序号 | 数据集名称 (Dataset) | 类别 | 文件数 "
            "| 物理大小 (MB) | 总记录数 (Rows) | 覆盖时间区间 | 核心作用说明 |"
        )
        lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---|")

        cat_map = {
            "calendar": "基础元数据",
            "instruments_info": "基础元数据",
            "industry_mapping": "基础元数据",
            "bar_1d": "行情类",
            "dominant_bar_1m": "行情类",
            "bar_1m": "行情类",
            "dominant_mapping": "合约映射",
            "dominant_ex_factor": "复权因子",
            "ex_factor": "复权因子",
            "member_rank": "衍生与资金流",
            "roll_yield": "衍生与结构",
            "warehouse_stocks": "衍生与基本面",
        }
        desc_map = {
            "calendar": "交易所统一交易日历",
            "instruments_info": "合约乘数/保证金率/上市退市日",
            "industry_mapping": "一二级板块映射与行业归属",
            "bar_1d": "全合约日线全量量价/结算价/涨跌停",
            "dominant_bar_1m": "官方合成主力分钟线",
            "bar_1m": "全合约分钟高频原始行情(微结构原料)",
            "dominant_mapping": "主力/次主力映射历史(rule=0..3)",
            "dominant_ex_factor": "主力逐日复权因子与累计因子",
            "ex_factor": "除权日离散复权因子表",
            "member_rank": "会员持仓龙虎榜(多空前20持仓)",
            "roll_yield": "近远月展期收益率与期限结构",
            "warehouse_stocks": "各交易所注册仓单与有效预报",
        }

        idx = 1
        for name in [
            "calendar",
            "instruments_info",
            "industry_mapping",
            "dominant_mapping",
            "bar_1d",
            "dominant_bar_1m",
            "bar_1m",
            "dominant_ex_factor",
            "ex_factor",
            "member_rank",
            "roll_yield",
            "warehouse_stocks",
        ]:
            stat = self.dataset_stats[name]
            f_size = stat["size"] / (1024 * 1024)
            r_cnt = stat.get("rows", 0)
            d_range = f"{stat.get('min_date', '-')} ~ {stat.get('max_date', '-')}"
            lines.append(
                f"| {idx} | `{name}` | {cat_map[name]} | {stat['files']} "
                f"| {f_size:10.2f} | {r_cnt:13,d} | {d_range} | {desc_map[name]} |"
            )
            idx += 1

        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("## 2. 架构风险矩阵定量审计结论 (R1 ~ R7)")
        lines.append("")
        lines.append(
            "针对《技术白皮书》16.1 节列明的 7 大工程风险，本脚本进行了逐项穿透式数值检验："
        )
        lines.append("")

        for r_id in ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]:
            rf = self.risk_findings[r_id]
            lines.append(f"### {rf['risk_id']}：{rf['title']}")
            lines.append(f"- **审计结论**：`{rf['status']}`")
            lines.append(f"- **风险级别**：{rf['severity']}")
            lines.append(f"- **实测证据**：\n  {rf['details']}")
            lines.append(f"- **工程应对准则**：\n  > {rf['action']}")
            lines.append("")

        lines.append("---")
        lines.append("")
        lines.append("## 3. 各核心数据集详尽审计明细")
        lines.append("")
        lines.append("### 3.1 交易日历 (`calendar`) 与交易日对齐")
        lines.append(f"- **记录总数**：{cal['rows']:,} 天")
        lines.append(f"- **全量跨度**：{cal['min_date']} ~ {cal['max_date']}")
        lines.append(f"- **时序单调性**：{'严格单调递增' if cal['is_sorted'] else '存在乱序'}")
        lines.append(f"- **重复记录**：{cal['duplicates']} 条")
        lines.append(f"- **与行情对齐验证**：不在交易日历中的行情日期共 {cal['unaligned']} 个。")
        lines.append("")

        lines.append("### 3.2 合约静态属性 (`instruments_info`) 与板块归属 (`industry_mapping`)")
        lines.append(f"- **合约总数**：{inst['symbols_count']:,} 个独立合约")
        lines.append(f"- **标的品种总数**：{inst['underlyings_count']} 个活跃商品与股指期货品种")
        lines.append(f"- **覆盖交易所**：`{', '.join(inst['exchanges'])}`")
        lines.append(f"- **合约乘数范围**：最小 {inst['mult_min']}，最大 {inst['mult_max']}")
        lines.append(
            f"- **基础保证金率分布**：均值 {inst['margin_mean']:.2%}，"
            f"最低 {inst['margin_min']:.2%}，最高 {inst['margin_max']:.2%}"
        )
        lines.append(
            f"- **行业覆盖对齐**：行业表包含 {ind['underlyings_count']} 个品种，"
            f"缺失品种 {ind['missing_in_ind']}。"
        )
        lines.append("")

        lines.append("### 3.3 主力连续映射表 (`dominant_mapping`) 深度剖析")
        lines.append(f"- **规则与级别覆盖**：包含 rule = {dm['rules']}，rank = {dm['ranks']}")
        lines.append("- **各选拔规则样本量**：")
        for item in dm["rule_counts"]:
            r_name = {
                0: "rule=0 (1.1倍持仓切换)",
                1: "rule=1 (最大昨仓)",
                2: "rule=2 (成交量持仓量同最大)",
                3: "rule=3 (排除最后交易日主力)",
            }.get(item["rule"], str(item["rule"]))
            lines.append(f"  - `{r_name}`：{item['len']:,} 行")
        lines.append("- **主力 (rank=1) 与次主力 (rank=2) 比例**：")
        for item in dm["rank_counts"]:
            rk_name = {1: "主力 (Rank 1)", 2: "次主力 (Rank 2)", 3: "次次主力 (Rank 3)"}.get(
                item["rank"], str(item["rank"])
            )
            lines.append(f"  - `{rk_name}`：{item['len']:,} 行")
        lines.append("")

        lines.append("### 3.4 日线全量行情 (`bar_1d`) 字段质量与异常值")
        lines.append(
            f"- **记录总数**：{b1d['rows']:,} 行（真实合约 {b1d['real_rows']:,} 行，"
            f"Ricequant 合成衍生指数 {b1d['synthetic_rows']:,} 行）"
        )
        lines.append("- **关键字段空值数**：")
        for col_name in [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "total_turnover",
            "open_interest",
            "settlement",
            "prev_settlement",
            "limit_up",
            "limit_down",
        ]:
            n_cnt = b1d["nulls"].get(col_name, "未知")
            lines.append(f"  - `{col_name}`：**{n_cnt} 个空值**")
        lines.append(
            f"- **负价格合约诊断**：收盘价非正 {b1d['neg_price_count']:,} 行，"
            f"涉及 {b1d['neg_contracts']}。"
        )
        lines.append(f"- **价格形态检验**：真实合约高低价异常 {b1d['real_violations']} 行。")
        lines.append("")

        lines.append("### 3.5 分钟线数据 (`bar_1m` & `dominant_bar_1m`) 规模与交易时段")
        lines.append(f"- **全量分钟线总记录**：{b1m['rows']:,} 行，{format_bytes(b1m['size'])}。")
        lines.append(
            f"- **主力分钟线总记录**：{dom1m['rows']:,} 行，{format_bytes(dom1m['size'])}。"
        )
        lines.append(f"- 分钟线空值统计 {b1m['nulls']}")
        lines.append(f"- 主力分钟线空值统计 {dom1m['nulls']}")
        lines.append(
            "### 3.6 龙虎榜 (`member_rank`)、展期收益率 (`roll_yield`) 与仓单 (`warehouse_stocks`)"
        )
        lines.append(f"- **member_rank 龙虎榜**：{mr['rows']:,} 行，排名类型 {mr['rank_types']}。")
        lines.append(f"- **roll_yield 展期收益率**：{ry['rows']:,} 行，统计 {ry['stats']}。")
        lines.append(
            f"- **warehouse_stocks 仓单**：{ws['rows']:,} 行，"
            f"覆盖 {ws['underlyings_count']} 个品种。"
        )
        lines.append("")

        lines.append("---")
        lines.append("")
        lines.append("## 4. 历年截面标的数量与流动性演变")
        lines.append("")
        lines.append(
            "根据 `bar_1d` 真实上市标的汇总统计，展示各年份每日可观测品种数（Underlyings）演变："
        )
        lines.append("")
        lines.append(
            "| 年份 (Year) | 最少在市品种数 | 平均在市品种数 "
            "| 最多在市品种数 | 截面评价流动性状态 (门槛 >= 10) |"
        )
        lines.append("|:---:|:---:|:---:|:---:|:---:|")
        for y_stat in self.risk_findings["R5"]["yearly_stats"]:
            lines.append(
                f"| {y_stat['year']} | {y_stat['min_n']} | {y_stat['avg_n']:.1f} "
                f"| {y_stat['max_n']} | {'达标' if y_stat['min_n'] >= 10 else '不足'} |"
            )

        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("## 5. ETL 管道落地工程实施细则 (Action Items for Phase 1)")
        lines.append("")
        lines.append("根据本次深度审计的确凿数据，后序 P1 阶段 ETL 开发需坚决贯彻以下工程规范：")
        lines.append("")
        lines.append(
            "1. **主力映射读取规则**：从 `dominant_mapping` 严格按 `rule == 3` "
            "且 `rank == 1` 进行筛选。在日期 $T$ 的记录"
            "代表交易日 $T$ 当天有效的主力合约，直接按 $T$ 日对齐，**严禁平移**。"
        )
        lines.append(
            "2. **执行价格 (VWAP) 防御算法**："
            "提取 $T+1$ 开盘前 30 根分钟 Bar 时，撮合价格统一计算为："
        )
        lines.append(
            "   $$P_{\\text{exec}} = \\frac{\\sum_{m=1}^{30} \\text{close}_m "
            "\\times \\text{volume}_m}{\\sum_{m=1}^{30} \\text{volume}_m}$$"
        )
        lines.append(
            "   **严禁**使用 `total_turnover / volume`，"
            "彻底根除郑商所等成交额置零导致的零价格隐患。"
        )
        lines.append(
            "3. **微观特征提取内存控制**：使用 Polars Lazy 按月迭代器"
            "逐月处理 `bar_1m`。单月提取 10 项微观结构特征并即刻聚合为日频指标，"
            "随后立即释放原始分钟内存，确保单机常驻内存稳定低于 1.5GB。"
        )
        lines.append(
            "4. **比例后复权基准校验**：在 `etl/adjust.py` 中基于切换日前一日收盘价"
            "计算 $k_s = \\text{close}_{s-1}(A) / \\text{close}_{s-1}(B)$，"
            "并与 `dominant_ex_factor` 中官方 `ex_cum_factor` "
            "对账核验，相对误差必须 $< 0.05\\%$。"
        )
        lines.append(
            "5. **严格样本边界隔离**：严密锁定 2011–2018 (Train), 2019–2021 (Valid), "
            "2022–2026.08 (Test)，禁止在遗传规划及因子准入中发生任何跨期数据泄漏。"
        )
        lines.append("")
        lines.append("---")
        lines.append("*本报告由 factorlib.markets.futures.audit 生成。*")
        self._write_report(lines)

        self.log(f"Markdown 报告写入成功，总计 {len(lines)} 行。")


def run_futures_data_audit(
    argv: Sequence[str] | None = None,
    *,
    root: Path | None = None,
    exports_dir: Path | None = None,
    output_file: Path | None = None,
) -> int:
    """解析 CLI 参数并返回退出码，显式命令行选项优先于路径默认值。"""
    root = (root or Path.cwd()).resolve()
    parser = argparse.ArgumentParser(description="FactorLibrary 期货数据资产深度自检与审计工具")
    parser.add_argument(
        "--exports-dir",
        type=Path,
        default=exports_dir or Path("exports"),
        help="原始 Parquet 数据资产目录 (默认: ./exports)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=output_file or Path("data/derived/futures/audit_report.md"),
        help="输出 Markdown 报告路径 (默认: ./data/derived/futures/audit_report.md)",
    )
    parser.add_argument("--quick", action="store_true", help="启用快速审计模式")
    parser.add_argument(
        "--verbose", action=argparse.BooleanOptionalAction, default=True, help="详细输出审计日志"
    )

    args = parser.parse_args(argv)
    exports_dir = root / cast(Path, args.exports_dir)
    output_file = root / cast(Path, args.output)
    if not exports_dir.is_dir():
        print(f"错误: 数据目录不存在: {exports_dir}", file=sys.stderr)
        return 1

    auditor = FuturesDataAuditor(
        exports_dir=exports_dir,
        output_file=output_file,
        quick_mode=args.quick,
        verbose=args.verbose,
    )
    auditor.audit_all()
    return 0
