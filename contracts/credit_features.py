"""资产 A 与资产 B 共享的 16 特征标准契约。

含时间戳防穿越校验、有限浮点数防 NaN/Inf 注入校验，且全局启用 extra='forbid'。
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

# 兼容旧 Kaggle / Notebook 列名到规范 snake_case 的映射表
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
    功能说明：10 维原始信贷特征输入契约，同时承载防字段注入、防 NaN/Inf
    与防时间穿越（Point-in-Time Leakage）校验；兼容规范 snake_case 与旧版别名。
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
        allow_inf_nan=False,
        description="无担保信贷余额占比（禁止 NaN/Inf）",
    )
    age: int = Field(..., ge=18, le=120, description="申请人年龄")
    past_due_30_59_days: int = Field(
        ...,
        alias="NumberOfTime30-59DaysPastDueNotWorse",
        ge=0,
        description="30-59天逾期次数",
    )
    debt_ratio: float = Field(
        ...,
        alias="DebtRatio",
        ge=0.0,
        allow_inf_nan=False,
        description="债务收入比（禁止 NaN/Inf）",
    )
    monthly_income: float | None = Field(
        default=None,
        alias="MonthlyIncome",
        ge=0.0,
        allow_inf_nan=False,
        description="月收入（允许缺失，由训练期中位数填充，禁止 NaN/Inf）",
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
        """
        功能说明：校验时间戳必须显式包含时区信息，避免跨时区比较失真。

        参数：
            value (datetime): 待校验的时间字段值。

        返回：
            datetime: 合法的带时区时间对象。

        异常：
            ValueError: 传入无时区裸时间时抛出。
        """
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "时间戳必须显式包含时区信息（如 +00:00 / Z），禁止裸时间。"
            )
        return value

    @model_validator(mode="after")
    def _prevent_time_travel_leakage(self) -> RawCreditFeatures:
        """
        功能说明：拦截特征快照时间晚于授信决策时间的未来信息穿越请求。

        返回：
            RawCreditFeatures: 校验通过的原始特征实例。

        异常：
            ValueError: feature_snapshot_time 晚于 decision_time 时抛出。
        """
        if self.feature_snapshot_time > self.decision_time:
            snap = self.feature_snapshot_time.isoformat()
            dec = self.decision_time.isoformat()
            raise ValueError(
                f"检测到时间穿越风险: feature_snapshot_time ({snap}) "
                f"晚于 decision_time ({dec})"
            )
        return self


class FullCreditFeatureVector(BaseModel):
    """
    功能说明：经特征流水线标准化与衍生后的 16 维完整特征向量。
    所有数值均为有限实数，缺失值已按训练期统计量确定性填充。
    """

    model_config = ConfigDict(extra="forbid")

    # 10 原始特征（清洗填充后全部为确定有限数值）
    revolving_utilization: float = Field(..., allow_inf_nan=False)
    age: float = Field(..., allow_inf_nan=False)
    past_due_30_59_days: float = Field(..., allow_inf_nan=False)
    debt_ratio: float = Field(..., allow_inf_nan=False)
    monthly_income: float = Field(..., allow_inf_nan=False)
    open_credit_lines: float = Field(..., allow_inf_nan=False)
    past_due_90_plus_days: float = Field(..., allow_inf_nan=False)
    real_estate_loans: float = Field(..., allow_inf_nan=False)
    past_due_60_89_days: float = Field(..., allow_inf_nan=False)
    num_dependents: float = Field(..., allow_inf_nan=False)

    # 6 衍生特征
    total_past_due_count: float = Field(
        ..., ge=0.0, allow_inf_nan=False, description="总逾期频次（三类逾期之和）"
    )
    severe_delinquency_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="逾期严重度（90天以上占比）",
    )
    weighted_delinquency_score: float = Field(
        ...,
        ge=0.0,
        allow_inf_nan=False,
        description="递进加权逾期总分（1:3:9）",
    )
    max_delinquency_level: int = Field(
        ..., ge=0, le=3, description="最高逾期水位线（0-3级）"
    )
    income_per_capita: float = Field(
        ...,
        ge=0.0,
        allow_inf_nan=False,
        description="人均月收入（月收入/(家属人数+1)）",
    )
    disposable_income_ratio: float = Field(
        ..., allow_inf_nan=False, description="可用余粮比（1 - 债务收入比）"
    )

    def to_ordered_list(
        self, feature_order: tuple[str, ...] = VALID_FEATURES
    ) -> list[float]:
        """
        功能说明：严格按训练期锁定的列顺序输出数值向量，杜绝推理列错位。

        参数：
            feature_order (tuple[str, ...]): 特征列顺序元组，默认使用 VALID_FEATURES。

        返回：
            list[float]: 与 feature_order 一一对应的浮点数特征列表。
        """
        data = self.model_dump()
        return [float(data[col]) for col in feature_order]
