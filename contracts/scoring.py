"""资产 A 违约打分微服务请求/响应与 SHAP 归因契约。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.credit_features import FullCreditFeatureVector, RawCreditFeatures


class ShapFactor(BaseModel):
    """
    功能说明：单条特征的 SHAP 局部白盒归因结构，禁止非有限浮点数。
    """

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    feature_value: float = Field(..., allow_inf_nan=False)
    shap_value: float = Field(..., allow_inf_nan=False)
    direction: Literal["increases_risk", "decreases_risk"]


class ScoreRequest(BaseModel):
    """
    功能说明：资产 A 违约打分请求契约（与下游业务红线策略解耦）。
    """

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(
        ..., min_length=3, max_length=64, description="脱敏后的业务申请单号"
    )
    trace_id: str = Field(
        ..., min_length=8, max_length=64, description="全链路审计追踪 ID"
    )
    features: RawCreditFeatures
    top_k_shap: int = Field(
        default=5, ge=1, le=16, description="返回 Top-K 的 SHAP 局部归因特征数"
    )


class ScoreResponse(BaseModel):
    """
    功能说明：资产 A 确定性量化响应契约，仅输出违约概率、模型阈值判定与白盒归因，
    严禁在模型服务层硬编码审批红线策略。
    """

    model_config = ConfigDict(extra="forbid")

    case_id: str
    trace_id: str
    model_version: str
    artifact_sha256: str
    threshold_used: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="代价敏感最优决策阈值",
    )
    pd_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="违约概率 Probability of Default",
    )
    model_high_risk_flag: bool = Field(
        ..., description="是否达到模型高风险阈值 (pd_score >= threshold_used)"
    )
    derived_features: FullCreditFeatureVector
    shap_top_factors: list[ShapFactor]
    latency_ms: float = Field(..., ge=0.0, allow_inf_nan=False)


class ScoringHealthResponse(BaseModel):
    """
    功能说明：资产 A 服务健康检查探针响应契约。
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    feature_count: int
