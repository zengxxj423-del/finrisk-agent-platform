"""特征列顺序对齐、NaN/Inf 校验、防时间穿越与 PR #2 前置契约单元测试。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pandas as pd
import pytest
from pydantic import ValidationError

from contracts.credit_features import VALID_FEATURES, RawCreditFeatures
from contracts.harness import CallerContext, RedactionResult, ToolEnvelopeRecord
from contracts.rules import RuleAtom, RuleCheckRequest, SqlASTResult
from contracts.scoring import ShapFactor
from services.credit_scoring_service.feature_pipeline import (
    ImputationStats,
    fit_imputation_stats,
    transform_raw_to_16_features,
)


def _valid_raw_payload(override: dict[str, object] | None = None) -> dict[str, object]:
    """
    功能说明：构造合法的 10 维原始信贷特征字典，供边界异常用例按需覆盖。

    参数：
        override (dict[str, object] | None): 需要覆盖的字段字典。

    返回：
        dict[str, object]: 测试请求特征字典。
    """
    now = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
    payload: dict[str, object] = {
        "decision_time": now.isoformat(),
        "feature_snapshot_time": (now - timedelta(minutes=15)).isoformat(),
        "revolving_utilization": 0.32,
        "age": 40,
        "past_due_30_59_days": 0,
        "debt_ratio": 0.28,
        "monthly_income": 15000.0,
        "open_credit_lines": 5,
        "past_due_90_plus_days": 0,
        "real_estate_loans": 1,
        "past_due_60_89_days": 0,
        "num_dependents": 1,
    }
    if override:
        payload.update(override)
    return payload


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_floats_rejected_across_contracts(bad_value: float) -> None:
    """验证 NaN/+Inf/-Inf 在原始特征、规则阈值与 SHAP 契约入口即被硬拦截。"""
    with pytest.raises(ValidationError):
        RawCreditFeatures.model_validate(_valid_raw_payload({"debt_ratio": bad_value}))

    with pytest.raises(ValidationError):
        RawCreditFeatures.model_validate(
            _valid_raw_payload({"revolving_utilization": bad_value})
        )

    with pytest.raises(ValidationError):
        RawCreditFeatures.model_validate(
            _valid_raw_payload({"monthly_income": bad_value})
        )

    with pytest.raises(ValidationError):
        RuleAtom(feature_name="debt_ratio", operator=">", threshold=bad_value)

    with pytest.raises(ValidationError):
        ShapFactor(
            feature_name="debt_ratio",
            feature_value=0.5,
            shap_value=bad_value,
            direction="increases_risk",
        )


def test_timezone_naive_and_cross_timezone_timestamps() -> None:
    """验证无时区裸时间被拒、跨时区等价时间放行、跨时区未来快照被拦截。"""
    with pytest.raises(ValidationError, match="时区"):
        RawCreditFeatures.model_validate(
            _valid_raw_payload({"decision_time": "2026-12-21T10:00:00"})
        )

    tz_shanghai = timezone(timedelta(hours=8))
    decision_utc = datetime(2026, 12, 21, 10, 0, tzinfo=UTC)
    same_instant_shanghai = decision_utc.astimezone(tz_shanghai)

    # 同一绝对时刻的跨时区表示应判定为合法
    valid_raw = RawCreditFeatures.model_validate(
        _valid_raw_payload(
            {
                "decision_time": decision_utc.isoformat(),
                "feature_snapshot_time": same_instant_shanghai.isoformat(),
            }
        )
    )
    assert valid_raw.feature_snapshot_time == valid_raw.decision_time

    # 东八区比 UTC 决策时刻晚 1 分钟，仍须拦截为时间穿越
    future_shanghai = same_instant_shanghai + timedelta(minutes=1)
    with pytest.raises(ValidationError, match="时间穿越"):
        RawCreditFeatures.model_validate(
            _valid_raw_payload(
                {
                    "decision_time": decision_utc.isoformat(),
                    "feature_snapshot_time": future_shanghai.isoformat(),
                }
            )
        )


def test_sentinel_values_and_ordered_vector_alignment() -> None:
    """验证 96/98 逾期哨兵值截断、训练期统计量拟合及 16 维严格列对齐。"""
    train_df = pd.DataFrame(
        {
            "MonthlyIncome": [4000.0, 6000.0, 10000.0, None],
            "NumberOfDependents": [0.0, 2.0, 2.0, None],
        }
    )
    stats = fit_imputation_stats(train_df, delinquency_cap=20)
    assert stats == ImputationStats(
        monthly_income_median=6000.0,
        num_dependents_median=2.0,
        delinquency_cap=20,
    )

    raw = RawCreditFeatures.model_validate(
        _valid_raw_payload(
            {
                "past_due_30_59_days": 96,
                "past_due_60_89_days": 98,
                "past_due_90_plus_days": 25,
                "monthly_income": None,
                "num_dependents": None,
            }
        )
    )
    vec = transform_raw_to_16_features(raw, stats)
    assert vec.past_due_30_59_days == 20.0
    assert vec.past_due_60_89_days == 20.0
    assert vec.past_due_90_plus_days == 20.0
    assert vec.monthly_income == 6000.0
    assert vec.num_dependents == 2.0
    assert vec.income_per_capita == pytest.approx(2000.0)

    ordered = vec.to_ordered_list(VALID_FEATURES)
    assert len(ordered) == 16
    assert ordered[0] == pytest.approx(vec.revolving_utilization)
    assert ordered[-1] == pytest.approx(vec.disposable_income_ratio)


def test_tool_envelope_forbids_auto_retry_for_side_effects() -> None:
    """验证契约级不变量：具备写副作用的 MCP 工具严禁开启 allow_auto_retry。"""
    with pytest.raises(ValidationError, match="allow_auto_retry"):
        ToolEnvelopeRecord(
            tool_name="approve_loan_disbursement",
            approved_schema_hash="a" * 64,
            observed_schema_hash="a" * 64,
            side_effect_level="NON_IDEMPOTENT_WRITE",
            allow_auto_retry=True,
        )

    readonly_env = ToolEnvelopeRecord(
        tool_name="score_credit_application",
        approved_schema_hash="a" * 64,
        observed_schema_hash="b" * 64,
        side_effect_level="READ_ONLY",
        allow_auto_retry=False,
        retry_attempt=0,
    )
    assert readonly_env.has_side_effect is False
    assert readonly_env.schema_hash_matched is False

    caller = CallerContext(
        caller_id="analyst-01",
        role="credit_analyst",
        allowed_tools=frozenset({"score_credit_application"}),
        trace_id="trace-auth-0001",
    )
    redaction = RedactionResult(
        redacted_text="客户 <PHONE_1> 申请授信",
        pii_detected=True,
        redaction_count=1,
        entity_types=["PHONE"],
        token_map_ref="mem-session-01",
    )
    assert "score_credit_application" in caller.allowed_tools
    assert redaction.pii_detected is True


def test_rule_check_request_and_sql_ast_contracts() -> None:
    """验证 RuleCheckRequest 与 SqlASTResult 契约对非法输入与未知字段的拦截。"""
    with pytest.raises(ValidationError, match="至少需提供一项"):
        RuleCheckRequest(trace_id="trace-rule-0001")

    with pytest.raises(ValidationError, match="未授权特征字段"):
        RuleCheckRequest(
            trace_id="trace-rule-0002",
            expression="debt_ratio > 0.85",
            sample_features={"hallucinated_col": 1.0},
        )

    valid_req = RuleCheckRequest(
        trace_id="trace-rule-0003",
        expression="debt_ratio > 0.85 and past_due_90_plus_days >= 2",
        sample_features={"debt_ratio": 0.9, "past_due_90_plus_days": 2.0},
    )
    assert valid_req.expression is not None

    sql_res = SqlASTResult(
        is_safe=True,
        is_readonly=True,
        sanitized_sql="SELECT case_id FROM credit_cases LIMIT 100",
        referenced_tables=["credit_cases"],
        limit_applied=100,
    )
    assert sql_res.is_readonly is True
