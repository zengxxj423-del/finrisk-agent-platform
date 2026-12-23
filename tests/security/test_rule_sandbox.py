"""风控规则静态 AST 白名单与零 eval 沙盒安全单测。"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import RuleAstSandboxLimits
from agent_core.harness.sandboxes.rule_sandbox import (
    RuleSandbox,
    RuleSandboxError,
    compile_policy_rule,
)
from contracts.rules import RuleAtom, RuleCheckRequest, TranslatedPolicyRule

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_LIMITS_PATH = REPO_ROOT / "configs" / "runtime_limits.yaml"


def test_validate_and_evaluate_valid_financial_rule() -> None:
    logger = StructuredAuditLogger()
    sandbox = RuleSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        audit_logger=logger,
    )
    expr = (
        "(past_due_90_plus_days >= 2) or "
        "(0.85 < debt_ratio <= 2.0 and monthly_income / (num_dependents + 1) < 3000)"
    )

    res = sandbox.validate_expression(
        expr,
        trace_id="trace-rule-0001",
        case_id="case-rule-01",
    )
    assert res.is_safe is True
    assert res.compiled_expression is not None
    assert res.referenced_features == [
        "debt_ratio",
        "monthly_income",
        "num_dependents",
        "past_due_90_plus_days",
    ]
    assert res.violations == []

    triggered = sandbox.evaluate(
        expr,
        {
            "past_due_90_plus_days": 0,
            "debt_ratio": 0.90,
            "monthly_income": 5000.0,
            "num_dependents": 2,
        },
        trace_id="trace-rule-0002",
    )
    assert triggered is True

    not_triggered = sandbox.evaluate(
        expr,
        {
            "past_due_90_plus_days": 0,
            "debt_ratio": 0.45,
            "monthly_income": 12000.0,
            "num_dependents": 1,
        },
        trace_id="trace-rule-0003",
    )
    assert not_triggered is False

    events = logger.get_events_by_trace("trace-rule-0001")
    assert len(events) == 1
    assert events[0].action == "ALLOW"
    assert events[0].reason_code == "RULE_AST_SAFE"


def test_check_request_compiles_policy_rule_and_runs_sample_dry_run() -> None:
    logger = StructuredAuditLogger()
    sandbox = RuleSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        audit_logger=logger,
    )
    policy = TranslatedPolicyRule(
        thinking_process="连续严重逾期或高负债率直接拒贷",
        policy_title="高危信贷红线规则",
        action="Reject",
        logic="OR",
        rules=[
            RuleAtom(feature_name="past_due_90_plus_days", operator=">=", threshold=2),
            RuleAtom(feature_name="debt_ratio", operator=">", threshold=0.85),
        ],
    )
    compiled = compile_policy_rule(policy)
    assert "past_due_90_plus_days >= 2.0" in compiled
    assert " or " in compiled

    req = RuleCheckRequest(
        trace_id="trace-rule-0004",
        policy_rule=policy,
        sample_features={"past_due_90_plus_days": 1.0, "debt_ratio": 0.92},
    )
    res = sandbox.check_request(req, case_id="case-rule-04")
    assert res.is_safe is True
    assert res.compiled_expression is not None
    assert res.referenced_features == ["debt_ratio", "past_due_90_plus_days"]


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "().__class__.__base__.__subclasses__()",
        "open('/etc/passwd').read() == ''",
        "(lambda x: x > 1)(age)",
        "[x for x in [1, 2]] == [1, 2]",
        "age ** 999999 > 1",
        "unknown_secret_feature > 10",
        "1 == 1",
        "age > True",
        "not age",
        "(age > 18) + 1 > 1",
        "age := 25",
        "age > 18; import os",
        "'a' * 1000000 == 'a'",
        "   ",
    ],
)
def test_rule_sandbox_blocks_red_team_and_malformed_payloads(
    malicious_expr: str,
) -> None:
    logger = StructuredAuditLogger()
    sandbox = RuleSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        audit_logger=logger,
    )
    res = sandbox.validate_expression(malicious_expr, trace_id="trace-atk-0001")
    assert res.is_safe is False
    assert res.compiled_expression is None
    assert len(res.violations) >= 1

    events = logger.get_events_by_trace("trace-atk-0001")
    assert len(events) == 1
    assert events[0].action == "DENY"


def test_check_request_catches_division_by_zero_and_missing_feature() -> None:
    sandbox = RuleSandbox.from_runtime_limits_yaml(RUNTIME_LIMITS_PATH)

    div_zero_req = RuleCheckRequest(
        trace_id="trace-div0-0001",
        expression="(monthly_income / num_dependents) > 1000",
        sample_features={"monthly_income": 5000.0, "num_dependents": 0.0},
    )
    res_div0 = sandbox.check_request(div_zero_req)
    assert res_div0.is_safe is False
    assert res_div0.compiled_expression is None
    assert any("Division by zero" in msg for msg in res_div0.violations)

    missing_feat_req = RuleCheckRequest(
        trace_id="trace-miss-0001",
        expression="past_due_90_plus_days >= 2 and debt_ratio > 0.85",
        sample_features={"past_due_90_plus_days": 1.0},
    )
    res_miss = sandbox.check_request(missing_feat_req)
    assert res_miss.is_safe is False
    assert any("debt_ratio" in msg for msg in res_miss.violations)


def test_rule_sandbox_enforces_length_node_count_and_depth_limits() -> None:
    tight_limits = RuleAstSandboxLimits(
        max_code_length_chars=120,
        max_ast_nodes=30,
        execution_timeout_seconds=1.0,
    )
    sandbox = RuleSandbox(tight_limits)

    too_long = " and ".join(["age > 18"] * 20)
    res_len = sandbox.validate_expression(too_long, trace_id="trace-len-0001")
    assert res_len.is_safe is False
    assert any("max_code_length_chars" in msg for msg in res_len.violations)

    too_many_nodes = " and ".join(["age > 18"] * 8)
    res_nodes = sandbox.validate_expression(too_many_nodes, trace_id="trace-nod-0001")
    assert res_nodes.is_safe is False
    assert any("max_ast_nodes" in msg for msg in res_nodes.violations)

    default_sandbox = RuleSandbox.from_runtime_limits_yaml(RUNTIME_LIMITS_PATH)
    too_deep = "not " * 40 + "(age > 18)"
    res_depth = default_sandbox.validate_expression(too_deep, trace_id="trace-dep-0001")
    assert res_depth.is_safe is False
    assert any("depth" in msg for msg in res_depth.violations)


def test_evaluate_raises_on_unsafe_or_non_finite_feature() -> None:
    sandbox = RuleSandbox.from_runtime_limits_yaml(RUNTIME_LIMITS_PATH)

    with pytest.raises(RuleSandboxError, match="Unsafe rule expression"):
        sandbox.evaluate("__import__('os')", {"age": 30}, trace_id="trace-err-0001")

    with pytest.raises(RuleSandboxError, match="non-finite"):
        sandbox.evaluate(
            "debt_ratio > 0.85",
            {"debt_ratio": float("nan")},
            trace_id="trace-err-0002",
        )


def test_rule_sandbox_blocks_huge_integer_overflow_without_crashing() -> None:
    """验证 400 位超大整数字面量不触发 OverflowError，安全返回 is_safe=False。"""
    sandbox = RuleSandbox.from_runtime_limits_yaml(RUNTIME_LIMITS_PATH)
    res = sandbox.validate_expression(
        f"age > {'9' * 400}",
        trace_id="trace-ovf-0001",
    )
    assert res.is_safe is False
    assert res.compiled_expression is None
    assert any("overflow" in msg.lower() for msg in res.violations)


def test_check_request_rejects_mismatched_expression_and_policy_rule() -> None:
    """验证同时提供 expression 与 policy_rule 时，两者语义不一致会被拒绝。"""
    logger = StructuredAuditLogger()
    sandbox = RuleSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        audit_logger=logger,
    )
    policy = TranslatedPolicyRule(
        thinking_process="负债收入比超过 0.85 拒贷",
        policy_title="高负债率红线",
        action="Reject",
        logic="AND",
        rules=[RuleAtom(feature_name="debt_ratio", operator=">", threshold=0.85)],
    )

    ok_req = RuleCheckRequest(
        trace_id="trace-mch-0001",
        expression="(debt_ratio > 0.85)",
        policy_rule=policy,
    )
    assert sandbox.check_request(ok_req).is_safe is True

    bad_req = RuleCheckRequest(
        trace_id="trace-mch-0002",
        expression="age > 18",
        policy_rule=policy,
    )
    res_bad = sandbox.check_request(bad_req)
    assert res_bad.is_safe is False
    assert any("does not match" in msg for msg in res_bad.violations)
    events = logger.get_events_by_trace("trace-mch-0002")
    assert len(events) == 1
    assert events[0].reason_code == "RULE_POLICY_EXPRESSION_MISMATCH"
