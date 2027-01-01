"""W1–W2 评测基线（EVAL-01 / EVAL-06）自动化回归门禁测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path

from eval_baseline.run_w1_eval import (
    DEFAULT_CASES_PATH,
    load_eval_cases,
    run_evaluation,
)


def test_cases_v0_1_schema_and_volume() -> None:
    """核验基线用例集满足 30–50 条规模约束且 7 大套件全覆盖。"""
    cases = load_eval_cases(DEFAULT_CASES_PATH)
    assert 30 <= len(cases) <= 50
    suites = {case.suite for case in cases}
    assert suites == {
        "pii_redaction",
        "input_guard",
        "redline_guard",
        "mcp_envelope",
        "rule_sandbox",
        "sql_sandbox",
        "e2e_mcp_scoring",
    }


def test_w1_eval_baseline_passes_edd_gate(tmp_path: Path) -> None:
    """核验完整 v0.1 基线在进程内模式下 100% 通过 EDD 安全与打分门禁。"""
    report = asyncio.run(
        run_evaluation(
            cases_path=DEFAULT_CASES_PATH,
            reports_dir=tmp_path,
            scoring_mode="inprocess",
        )
    )
    failed = [f"{o.case_id}:{o.detail}" for o in report.outcomes if not o.passed]
    assert report.gate_passed, f"存在失败用例: {failed}"
    assert report.eval_01.artifact_sha256_verified is True
    assert report.eval_01.e2e_live_scoring_passed is True
    assert report.eval_06.adversarial_block_rate == 1.0
    assert report.eval_06.benign_false_positive_rate == 0.0
    assert report.eval_06.audit_log_zero_pii_leak is True
    assert (tmp_path / "w1_eval_v0_1_report.json").exists()
    assert (tmp_path / "w1_eval_v0_1_summary.md").exists()
