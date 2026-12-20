"""资产 A 与资产 B 共享的 16 特征标准契约。

含时间戳防穿越校验，且全局启用 extra='forbid'。
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RAW_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "revolving_utilization",
    "age",
    "past_due_30_59_days",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "past_due_90_plus_days",
    "real_estate_loans",
    "past_due_60_89_days",
    "num_dependents",
)

DERIVED_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "total_past_due_count",
    "severe_delinquency_ratio",
    "weighted_delinquency_score",
    "max_delinquency_level",
    "income_per_capita",
    "disposable_income_ratio",
)

# 全系统（资产 A 模型 + 资产 B 规则翻译）共享的 16 标准特征有序白名单
VALID_FEATURES: Final[tuple[str, ...]] = RAW_FEATURE_NAMES + DERIVED_FEATURE_NAMES
VALID_FEATURES_SET: Final[frozenset[str]] = frozenset(VALID_FEATURES)

# 兼容旧 Kaggle / Notebook 列名到规范 ‘snake_case’ 的映射表
LEGACY_TO_CANONICAL_COLUMNS: Final[dict[str, str]] = {
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "past_due_30_59_days",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "past_due_90_plus_days",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "past_due_60_89_days",
    "NumberOfDependents": "num_dependents",
}


class RawCreditFeatures(BaseModel):
    """
    10 维原始信贷特征输入契约 + 防时间穿越校验
    同时支持规范 snake_case 字段名与旧版 Kaggle/Notebook 别名
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    decision_time: datetime = Field(
        ..., description="授信决策时间点（必须带时区，如 UTC ISO-8601）"
    )
    feature_snapshot_time: datetime = Field(
        ..., description="特征采集快照时间点（必须 <= decision_time，防止时间穿越）"
    )

    revolving_utilization: float = Field(
        ...,
        alias="RevolvingUtilizationOfUnsecuredLines",
        ge=0.0,
        description="无担保信贷余额占比",
    )
    age: int = Field(..., ge=18, le=120, description="申请人年龄")
    past_due_30_59_days: int = Field(
        ...,
        alias="NumberOfTime30-59DaysPastDueNotWorse",
        ge=0,
        description="30-59天逾期次数",
    )
    debt_ratio: float = Field(..., alias="DebtRatio", ge=0.0, description="债务收入比")
    monthly_income: float | None = Field(
        default=None,
        alias="MonthlyIncome",
        ge=0.0,
        description="月收入（允许缺失，由训练期中位数填充）",
    )
    open_credit_lines: int = Field(
        ...,
        alias="NumberOfOpenCreditLinesAndLoans",
        ge=0,
        description="开放信贷与贷款数量",
    )
    past_due_90_plus_days: int = Field(
        ..., alias="NumberOfTimes90DaysLate", ge=0, description="90天以上严重逾期次数"
    )
    real_estate_loans: int = Field(
        ..., alias="NumberRealEstateLoansOrLines", ge=0, description="房地产贷款数量"
    )
    past_due_60_89_days: int = Field(
        ...,
        alias="NumberOfTime60-89DaysPastDueNotWorse",
        ge=0,
        description="60-89天逾期次数",
    )
    num_dependents: int | None = Field(
        default=None,
        alias="NumberOfDependents",
        ge=0,
        le=30,
        description="家属人数（允许缺失）",
    )

    @field_validator("decision_time", "feature_snapshot_time")
    @classmethod
    def _require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "时间戳必须显式包含时区信息（如 +00:00 / Z），禁止裸时间。"
            )
        return value

    @model_validator(mode="after")
    def _prevent_time_travel_leakage(self) -> RawCreditFeatures:
        if self.feature_snapshot_time > self.decision_time:
            snap = self.feature_snapshot_time.isoformat()
            dec = self.decision_time.isoformat()
            raise ValueError(
                f"检测到时间穿越风险: feature_snapshot_time ({snap}) "
                f"晚于 decision_time ({dec})"
            )
        return self


class FullCreditFeatureVector(BaseModel):
    """经特征流水线标准化与衍生后的 16 维完整特征向量 (缺失值已按训练期统计量填充)"""

    model_config = ConfigDict(extra="forbid")

    # 10 原始特征（清洗填充后全部为确定数值）
    revolving_utilization: float
    age: float
    past_due_30_59_days: float
    debt_ratio: float
    monthly_income: float
    open_credit_lines: float
    past_due_90_plus_days: float
    real_estate_loans: float
    past_due_60_89_days: float
    num_dependents: float

    # 6 衍生特征
    total_past_due_count: float = Field(..., description="总逾期频次（三类逾期之和）")
    severe_delinquency_ratio: float = Field(
        ..., ge=0.0, le=1.0, description="逾期严重度（90天以上占比）"
    )
    weighted_delinquency_score: float = Field(
        ..., ge=0.0, description="递进加权逾期总分（1:3:9）"
    )
    max_delinquency_level: int = Field(
        ..., ge=0, le=3, description="最高逾期水位线（0-3级）"
    )
    income_per_capita: float = Field(
        ..., ge=0.0, description="人均月收入（月收入/(家属人数+1)）"
    )
    disposable_income_ratio: float = Field(
        ..., description="可用余粮比（1 - 债务收入比）"
    )

    def to_ordered_list(
        self, feature_order: tuple[str, ...] = VALID_FEATURES
    ) -> list[float]:
        """严格按训练期锁定的列顺序输出数值向量，杜绝列错位"""
        data = self.model_dump()
        return [float(data[col]) for col in feature_order]
