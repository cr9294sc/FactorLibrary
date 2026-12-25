"""anon400 匿名因子独立派生数据与研究模块。

``cube``、``xray`` 与 ``decoder`` 符号直接导出；``models`` 依赖可选的 PyTorch，
通过 PEP 562 ``__getattr__`` 延迟导入以保持包导入轻量。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from factorlib.markets.stocks.anon400.cube import (
    CUBE_DTYPE,
    CUBE_LAYOUT,
    CUBE_SCHEMA_VERSION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_CHUNK_BYTES,
    DEFAULT_MIN_FEATURE_COVERAGE,
    HARD_MAX_CHUNK_BYTES,
    Anon400Cube,
    Anon400CubeChunk,
    build_anon400_cube,
    open_anon400_cube,
)
from factorlib.markets.stocks.anon400.decoder import (
    PURE_RQ_CAUSAL_FIELDS,
    CandidateExpr,
    DecodeMatchRecord,
    DecoderConfig,
    DictionaryAuditStats,
    WhiteboxDecodeReport,
    WhiteboxDictionary,
    assert_pure_rq_fields,
    bh_fdr_adjust,
    build_whitebox_dictionary,
    cross_sectional_spearman_batch_day,
    daily_spearman_accelerated,
    daily_spearman_exact,
    deduplicate_numerical_near_duplicates,
    load_pure_rq_panel,
    run_whitebox_decoder,
)
from factorlib.markets.stocks.anon400.xray import (
    DEFAULT_HOLDING_HORIZONS,
    Anon400CubeLike,
    BarraCrossSectionResult,
    BarraXRayConfig,
    BarraXRayReport,
    FactorXRayRecord,
    LagHalfLifeEstimate,
    estimate_lag_decay_half_life,
    run_barra_xray,
    solve_barra_cross_section,
)

if TYPE_CHECKING:
    from factorlib.markets.stocks.anon400.models import (
        DEFAULT_MLP_SEEDS,
        DEFAULT_RIDGE_ALPHAS,
        DateFeatureChunk,
        FeatureChunkProvider,
        ICLossStats,
        ModelSplit,
        ResidualMLP,
        ResidualMLPConfig,
        ResidualMLPResult,
        RunAuditMetadata,
        SeedRunResult,
        StreamingRidgeConfig,
        StreamingRidgeModel,
        StreamingRidgeResult,
        array_chunk_provider,
        build_calendar_split,
        compute_cross_sectional_metrics,
        compute_seed_dispersion,
        daily_cross_sectional_ic_loss,
        fit_predict_residual_mlp_ensemble,
        fit_predict_streaming_ridge,
        get_git_sha,
    )

_MODELS_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_MLP_SEEDS",
        "DEFAULT_RIDGE_ALPHAS",
        "DateFeatureChunk",
        "FeatureChunkProvider",
        "ICLossStats",
        "ModelSplit",
        "ResidualMLP",
        "ResidualMLPConfig",
        "ResidualMLPResult",
        "RunAuditMetadata",
        "SeedRunResult",
        "StreamingRidgeConfig",
        "StreamingRidgeModel",
        "StreamingRidgeResult",
        "array_chunk_provider",
        "build_calendar_split",
        "compute_cross_sectional_metrics",
        "compute_seed_dispersion",
        "daily_cross_sectional_ic_loss",
        "fit_predict_residual_mlp_ensemble",
        "fit_predict_streaming_ridge",
        "get_git_sha",
    }
)


def __getattr__(name: str) -> Any:
    if name in _MODELS_EXPORTS:
        from factorlib.markets.stocks.anon400 import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _MODELS_EXPORTS)


__all__ = [
    "CUBE_DTYPE",
    "CUBE_LAYOUT",
    "CUBE_SCHEMA_VERSION",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_HOLDING_HORIZONS",
    "DEFAULT_MAX_CHUNK_BYTES",
    "DEFAULT_MIN_FEATURE_COVERAGE",
    "DEFAULT_MLP_SEEDS",
    "DEFAULT_RIDGE_ALPHAS",
    "HARD_MAX_CHUNK_BYTES",
    "PURE_RQ_CAUSAL_FIELDS",
    "Anon400Cube",
    "Anon400CubeChunk",
    "Anon400CubeLike",
    "BarraCrossSectionResult",
    "BarraXRayConfig",
    "BarraXRayReport",
    "CandidateExpr",
    "DateFeatureChunk",
    "DecodeMatchRecord",
    "DecoderConfig",
    "DictionaryAuditStats",
    "FactorXRayRecord",
    "FeatureChunkProvider",
    "ICLossStats",
    "LagHalfLifeEstimate",
    "ModelSplit",
    "ResidualMLP",
    "ResidualMLPConfig",
    "ResidualMLPResult",
    "RunAuditMetadata",
    "SeedRunResult",
    "StreamingRidgeConfig",
    "StreamingRidgeModel",
    "StreamingRidgeResult",
    "WhiteboxDecodeReport",
    "WhiteboxDictionary",
    "array_chunk_provider",
    "assert_pure_rq_fields",
    "bh_fdr_adjust",
    "build_anon400_cube",
    "build_calendar_split",
    "build_whitebox_dictionary",
    "compute_cross_sectional_metrics",
    "compute_seed_dispersion",
    "cross_sectional_spearman_batch_day",
    "daily_cross_sectional_ic_loss",
    "daily_spearman_accelerated",
    "daily_spearman_exact",
    "deduplicate_numerical_near_duplicates",
    "estimate_lag_decay_half_life",
    "fit_predict_residual_mlp_ensemble",
    "fit_predict_streaming_ridge",
    "get_git_sha",
    "load_pure_rq_panel",
    "open_anon400_cube",
    "run_barra_xray",
    "run_whitebox_decoder",
    "solve_barra_cross_section",
]
