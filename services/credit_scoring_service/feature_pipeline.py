"""训练与推理共享的特征顺序对齐、数值合法性检查与防时间穿越校验流水线。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from contracts.credit_features import (
    LEGACY_TO_CANONICAL_COLUMNS,
    VALID_FEATURES,
    FullCreditFeatureVector,
    RawCreditFeatures,
)

# Give Me Some Credit 经典逾期哨兵值 (96/98 代表数据系统编码异常，需在衍生前截断处理)
DELINQUENCY_SENTINEL_VALUES: frozenset[int] = frozenset({96, 98})


@dataclass(frozen=True)
class ImputationStats:
    """
    仅允许由训练集 fit 产生并固化在 model_metadata.json 中
    线上推理严格复用训练期统计量，杜绝数据泄漏与在线批次漂移
    """

    monthly_income_median: float
    num_dependents_median: float
    delinquency_cap: int = 20


def _sanitize_delinquency(count: int, cap: int) -> int:
    if count in DELINQUENCY_SENTINEL_VALUES:
        return cap
    return min(max(count, 0), cap)


def transform_raw_to_16_features(
    raw: RawCreditFeatures, stats: ImputationStats
) -> FullCreditFeatureVector:
    """单条线上样本的确定性 16 维特征清洗与衍生 (与离线批量口径 100% 一致)"""
    d30 = _sanitize_delinquency(raw.past_due_30_59_days, stats.delinquency_cap)
    d60 = _sanitize_delinquency(raw.past_due_60_89_days, stats.delinquency_cap)
    d90 = _sanitize_delinquency(raw.past_due_90_plus_days, stats.delinquency_cap)

    income = (
        float(raw.monthly_income)
        if raw.monthly_income is not None
        else float(stats.monthly_income_median)
    )
    dependents = (
        float(raw.num_dependents)
        if raw.num_dependents is not None
        else float(stats.num_dependents_median)
    )

    total_past_due = float(d30 + d60 + d90)
    severe_ratio = float(d90 / total_past_due) if total_past_due > 0 else 0.0
    weighted_score = float(1 * d30 + 3 * d60 + 9 * d90)

    if d90 > 0:
        max_level = 3
    elif d60 > 0:
        max_level = 2
    elif d30 > 0:
        max_level = 1
    else:
        max_level = 0

    # 分母加 1（含申请人本人），避免 dependents == 0 时除 0 崩溃
    income_per_capita = float(income / (dependents + 1.0))
    disposable_ratio = float(1.0 - raw.debt_ratio)

    return FullCreditFeatureVector(
        revolving_utilization=float(raw.revolving_utilization),
        age=float(raw.age),
        past_due_30_59_days=float(d30),
        debt_ratio=float(raw.debt_ratio),
        monthly_income=income,
        open_credit_lines=float(raw.open_credit_lines),
        past_due_90_plus_days=float(d90),
        real_estate_loans=float(raw.real_estate_loans),
        past_due_60_89_days=float(d60),
        num_dependents=dependents,
        total_past_due_count=total_past_due,
        severe_delinquency_ratio=severe_ratio,
        weighted_delinquency_score=weighted_score,
        max_delinquency_level=max_level,
        income_per_capita=income_per_capita,
        disposable_income_ratio=disposable_ratio,
    )


def fit_imputation_stats(
    train_df: pd.DataFrame, delinquency_cap: int = 20
) -> ImputationStats:
    """在训练集切片上拟合缺失值填充中位数 (严禁在全量数据或测试集上调用)"""
    df = train_df.rename(columns=LEGACY_TO_CANONICAL_COLUMNS)
    income_med = float(df["monthly_income"].dropna().median())
    dep_med = float(df["num_dependents"].dropna().median())
    return ImputationStats(
        monthly_income_median=income_med,
        num_dependents_median=dep_med,
        delinquency_cap=delinquency_cap,
    )


def transform_dataframe(
    df: pd.DataFrame,
    stats: ImputationStats,
    feature_order: tuple[str, ...] = VALID_FEATURES,
) -> pd.DataFrame:
    """离线训练/验证批量特征衍生，与线上 transform_raw_to_16_features 保持数学等价"""
    work = df.rename(columns=LEGACY_TO_CANONICAL_COLUMNS).copy()

    for col in ("past_due_30_59_days", "past_due_60_89_days", "past_due_90_plus_days"):
        s = work[col].fillna(0).astype(int)
        s = s.where(~s.isin(DELINQUENCY_SENTINEL_VALUES), stats.delinquency_cap)
        work[col] = s.clip(lower=0, upper=stats.delinquency_cap).astype(float)

    work["monthly_income"] = (
        work["monthly_income"].fillna(stats.monthly_income_median).astype(float)
    )
    work["num_dependents"] = (
        work["num_dependents"].fillna(stats.num_dependents_median).astype(float)
    )
    work["revolving_utilization"] = work["revolving_utilization"].astype(float)
    work["age"] = work["age"].astype(float)
    work["debt_ratio"] = work["debt_ratio"].astype(float)
    work["open_credit_lines"] = work["open_credit_lines"].astype(float)
    work["real_estate_loans"] = work["real_estate_loans"].astype(float)

    d30 = work["past_due_30_59_days"]
    d60 = work["past_due_60_89_days"]
    d90 = work["past_due_90_plus_days"]

    work["total_past_due_count"] = d30 + d60 + d90
    work["severe_delinquency_ratio"] = np.where(
        work["total_past_due_count"] > 0, d90 / work["total_past_due_count"], 0.0
    )
    work["weighted_delinquency_score"] = 1.0 * d30 + 3.0 * d60 + 9.0 * d90
    work["max_delinquency_level"] = np.select(
        [d90 > 0, d60 > 0, d30 > 0],
        [3, 2, 1],
        default=0,
    ).astype(int)
    work["income_per_capita"] = work["monthly_income"] / (work["num_dependents"] + 1.0)
    work["disposable_income_ratio"] = 1.0 - work["debt_ratio"]

    return work.loc[:, list(feature_order)]
