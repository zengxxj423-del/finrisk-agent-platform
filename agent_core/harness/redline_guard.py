"""后置金融拒贷红线代码层硬拦截护栏（读取 configs/redlines.yaml，不依赖 Prompt）。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import RedlinePolicyConfig
from contracts.credit_features import RawCreditFeatures
from contracts.harness import GuardAction, GuardrailResult
from contracts.scoring import ScoreResponse

RiskTier = Literal["LOW", "MEDIUM", "HIGH", "REJECTED"]


class RedlineEvaluationInput(BaseModel):
    """
    功能说明：红线评估输入契约。强制接收原始未填充月收入，
    防与资产 A 训练期中位数填充冲突引发 DTI 误杀。
    """

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(..., min_length=8, max_length=64)
    case_id: str | None = None
    pd_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    past_due_90_plus_days: int = Field(ge=0)
    debt_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    raw_monthly_income: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    observed_model_version: str | None = Field(
        default=None,
        description="资产 A 实际返回模型版本，用于核对是否与红线校准版本一致",
    )
    blacklist_hit: bool = False
    sanction_or_aml_hit: bool = False

    @classmethod
    def from_scoring_result(
        cls,
        raw_features: RawCreditFeatures,
        score_response: ScoreResponse,
        *,
        blacklist_hit: bool = False,
        sanction_or_aml_hit: bool = False,
    ) -> RedlineEvaluationInput:
        """
        功能说明：从 PR #1 原始输入契约与资产 A 响应构造红线评估输入，
        从接口层杜绝下游误传经中位数填充后的 derived_features.monthly_income。

        参数：
            raw_features (RawCreditFeatures): 原始 10 维信贷特征输入。
            score_response (ScoreResponse): 资产 A 确定性打分微服务响应。
            blacklist_hit (bool): 是否命中黑名单。
            sanction_or_aml_hit (bool): 是否命中反洗钱/制裁名单。

        返回：
            RedlineEvaluationInput: 校验通过的红线评估输入对象。
        """
        return cls(
            trace_id=score_response.trace_id,
            case_id=score_response.case_id,
            pd_score=score_response.pd_score,
            # 使用特征流水线截断哨兵值（96/98 -> cap）后的确定性严重逾期次数
            past_due_90_plus_days=int(
                score_response.derived_features.past_due_90_plus_days
            ),
            debt_ratio=raw_features.debt_ratio,
            # 严格使用原始未填充月收入，避免无收入样本被 DTI 红线误杀
            raw_monthly_income=raw_features.monthly_income,
            observed_model_version=score_response.model_version,
            blacklist_hit=blacklist_hit,
            sanction_or_aml_hit=sanction_or_aml_hit,
        )


class RedlineGuard:
    """
    功能说明：严格按 configs/redlines.yaml 执行无短路硬拒贷、
    模型版本一致性核对与 PD 风险分层路由，返回 GuardrailResult。
    """

    def __init__(
        self,
        policy: RedlinePolicyConfig,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        """
        功能说明：初始化金融拒贷红线护栏。

        参数：
            policy (RedlinePolicyConfig): 已通过连续性校验的红线策略配置。
            audit_logger (StructuredAuditLogger | None): 可选审计日志记录器。
        """
        self._policy = policy
        self._audit_logger = audit_logger

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> RedlineGuard:
        """
        功能说明：从 YAML 策略文件直接构造红线护栏实例。

        参数：
            path (str | Path): configs/redlines.yaml 文件路径。
            audit_logger (StructuredAuditLogger | None): 可选审计日志记录器。

        返回：
            RedlineGuard: 护栏实例。
        """
        return cls(
            policy=RedlinePolicyConfig.from_yaml(path),
            audit_logger=audit_logger,
        )

    def evaluate(self, payload: RedlineEvaluationInput) -> GuardrailResult:
        """
        功能说明：无短路评估全部 5 条硬拒贷红线；未触发硬拒贷时进一步校验
        模型版本校准一致性并按 PD 区间输出标准放行 / 深度尽调 / HITL 裁决。

        参数：
            payload (RedlineEvaluationInput): 红线评估强类型输入。

        返回：
            GuardrailResult: 包含裁决动作、原因码与完整触发红线清单的结果对象。
        """
        started = time.perf_counter()
        rules = self._policy.hard_reject_redlines
        tiers = self._policy.risk_tiers
        triggered: list[str] = []

        # 严禁短路：完整收集所有触发的硬拒贷原因，满足金融 Adverse Action 披露要求
        if payload.pd_score >= rules.max_pd_auto_reject:
            triggered.append(
                f"PD_AUTO_REJECT: pd_score={payload.pd_score:.6f} "
                f">= {rules.max_pd_auto_reject}"
            )

        if payload.past_due_90_plus_days >= rules.max_past_due_90_plus_count:
            triggered.append(
                "PAST_DUE_90_PLUS_REJECT: "
                f"past_due_90_plus_days={payload.past_due_90_plus_days} "
                f">= {rules.max_past_due_90_plus_count}"
            )

        # 仅在原始未填充月收入 >= min_income_for_dti_redline 时启用 DTI 红线
        dti_evaluated = (
            payload.raw_monthly_income is not None
            and payload.raw_monthly_income >= rules.min_income_for_dti_redline
        )
        if dti_evaluated and payload.debt_ratio > rules.max_debt_ratio_with_income:
            triggered.append(
                f"DTI_WITH_INCOME_REJECT debt_ratio={payload.debt_ratio:.4f} "
                f"> {rules.max_debt_ratio_with_income} "
                f"(raw_monthly_income={payload.raw_monthly_income:.2f})"
            )

        if rules.forbid_blacklist_hit and payload.blacklist_hit:
            triggered.append("BLACKLIST_HIT_REJECT")

        if rules.forbid_sanction_or_aml_hit and payload.sanction_or_aml_hit:
            triggered.append("SANCTION_OR_AML_HIT_REJECT")

        redline_triggered = len(triggered) > 0
        model_version_mismatch = (
            payload.observed_model_version is not None
            and payload.observed_model_version
            != self._policy.calibrated_model_version
        )
        requires_deep_dd = False
        requires_hitl = False

        if redline_triggered:
            action: GuardAction = "DENY"
            risk_tier: RiskTier = "REJECTED"
            reason_code = "HARD_REDLINE_REJECT"
            message = f"Triggered {len(triggered)} hard redline(s)."
        elif model_version_mismatch:
            # 模型版本与红线校准版本不一致时，禁止自动放行，强制挂起人工复核
            action = "HOLD_FOR_HITL"
            risk_tier = "HIGH"
            reason_code = "MODEL_VERSION_MISMATCH_HITL"
            requires_hitl = True
            message = (
                f"Observed model '{payload.observed_model_version}' differs from "
                f"calibrated policy model '{self._policy.calibrated_model_version}'; "
                "hold for human-in-the-loop review."
            )
        elif payload.pd_score < tiers.low_risk_max_pd:
            action = "ALLOW"
            risk_tier = "LOW"
            reason_code = "LOW_RISK_PASS"
            message = "PD below low-risk threshold; standard approval path."
        elif payload.pd_score < tiers.medium_risk_max_pd:
            action = "ALLOW"
            risk_tier = "MEDIUM"
            reason_code = "MEDIUM_RISK_DEEP_DD"
            requires_deep_dd = True
            message = "Medium risk tier; trigger deep due-diligence subflow."
        else:
            action = "HOLD_FOR_HITL"
            risk_tier = "HIGH"
            reason_code = "HIGH_RISK_HITL_HOLD"
            requires_hitl = True
            message = "High risk tier; hold for human-in-the-loop approval."

        result = GuardrailResult(
            action=action,
            guard_name="redline_guard",
            reason_code=reason_code,
            message=message,
            metadata={
                "policy_version": self._policy.policy_version,
                "calibrated_model_version": self._policy.calibrated_model_version,
                "observed_model_version": payload.observed_model_version,
                "model_version_mismatch": model_version_mismatch,
                "risk_tier": risk_tier,
                "redline_triggered": redline_triggered,
                "requires_deep_dd": requires_deep_dd,
                "requires_hitl": requires_hitl,
                "dti_redline_evaluated": dti_evaluated,
                "triggered_redlines": triggered,
            },
        )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if self._audit_logger is not None:
            self._audit_logger.log(
                trace_id=payload.trace_id,
                case_id=payload.case_id,
                component="redline_guard",
                action=action,
                reason_code=reason_code,
                redline_triggered=redline_triggered,
                latency_ms=latency_ms,
            )

        return result
