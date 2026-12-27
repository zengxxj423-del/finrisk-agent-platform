"""资产 A FastAPI 打分服务与资产 B MCP Server + Harness 跨服务端到端联调集成测试。"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from mcp.server import ServerRequestContext
from mcp.types import CallToolRequestParams, TextContent

from agent_core.clients.scoring_client import ScoringClient
from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.input_guard import InputGuard
from agent_core.harness.mcp_envelope_guard import McpEnvelopeGuard
from agent_core.harness.redline_guard import RedlineEvaluationInput, RedlineGuard
from agent_core.mcp_servers.credit_scoring_mcp import (
    SCORE_TOOL_NAME,
    CreditScoringMcpService,
    build_score_tool_definition,
    create_mcp_server,
)
from contracts.credit_features import VALID_FEATURES, RawCreditFeatures
from contracts.scoring import ScoreRequest, ScoreResponse
from services.credit_scoring_service.app import create_app
from services.credit_scoring_service.feature_pipeline import (
    ImputationStats,
    transform_dataframe,
)
from services.credit_scoring_service.model_registry import (
    CreditScoringEngine,
    ModelMetadata,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE_PATH = REPO_ROOT / "configs" / "mcp_tool_hashes.lock.json"
RUNTIME_LIMITS_PATH = REPO_ROOT / "configs" / "runtime_limits.yaml"
REDLINES_PATH = REPO_ROOT / "configs" / "redlines.yaml"


def _build_in_memory_scoring_engine() -> CreditScoringEngine:
    """构造内存微型真实 LightGBM + TreeExplainer 引擎，避免依赖外部权重文件。"""
    rng = np.random.default_rng(2026)
    n_samples = 160
    raw_df = pd.DataFrame(
        {
            "revolving_utilization": rng.uniform(0.0, 1.0, n_samples),
            "age": rng.integers(22, 68, n_samples),
            "past_due_30_59_days": rng.integers(0, 3, n_samples),
            "debt_ratio": rng.uniform(0.05, 1.2, n_samples),
            "monthly_income": rng.uniform(4000.0, 22000.0, n_samples),
            "open_credit_lines": rng.integers(1, 12, n_samples),
            "past_due_90_plus_days": rng.integers(0, 3, n_samples),
            "real_estate_loans": rng.integers(0, 3, n_samples),
            "past_due_60_89_days": rng.integers(0, 2, n_samples),
            "num_dependents": rng.integers(0, 4, n_samples),
        }
    )
    stats = ImputationStats(monthly_income_median=5400.0, num_dependents_median=0.0)
    x_train = transform_dataframe(raw_df, stats)
    y_train = (
        (x_train["past_due_90_plus_days"] >= 2) | (x_train["debt_ratio"] > 0.95)
    ).astype(int)

    booster = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_leaves": 7, "seed": 2026},
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=15,
    )
    metadata = ModelMetadata(
        model_version="lgbm-16feat-v0.1.0",
        artifact_filename="in_memory_e2e.txt",
        artifact_sha256="e" * 64,
        threshold_used=0.062795,
        feature_order=VALID_FEATURES,
        imputation_stats=stats,
    )
    return CreditScoringEngine(booster=booster, metadata=metadata)


@pytest.mark.integration
def test_mcp_to_asset_a_to_redline_end_to_end_pipeline() -> None:
    """
    端到端闭环验证：
    MCP Server (mcp==2.3.0) -> InputGuard -> McpEnvelopeGuard (真实锁文件)
    -> ScoringClient (httpx.ASGITransport) -> 真实 FastAPI 资产 A (/health, /v1/score)
    -> 真实 LightGBM + SHAP -> RedlineGuard.from_scoring_result -> 全链路审计追踪。
    """
    engine = _build_in_memory_scoring_engine()
    asset_a_app = create_app(engine=engine)
    audit_logger = StructuredAuditLogger()
    tool_def = build_score_tool_definition()
    envelope_guard = McpEnvelopeGuard.from_json(
        LOCK_FILE_PATH,
        approved_input_schemas={tool_def.name: tool_def.input_schema},
        audit_logger=audit_logger,
    )
    redline_guard = RedlineGuard.from_yaml(REDLINES_PATH, audit_logger=audit_logger)

    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    dummy_ctx = cast(ServerRequestContext[Any], object())

    async def _run() -> None:
        async with asset_a_app.router.lifespan_context(asset_a_app):
            transport = httpx.ASGITransport(app=asset_a_app)
            scoring_client = ScoringClient.from_runtime_limits_yaml(
                RUNTIME_LIMITS_PATH,
                base_url="http://asset-a.internal",
                transport=transport,
                audit_logger=audit_logger,
            )
            service = CreditScoringMcpService(
                scoring_client=scoring_client,
                envelope_guard=envelope_guard,
                input_guard=InputGuard(audit_logger=audit_logger),
                tool_definition=tool_def,
                audit_logger=audit_logger,
            )
            server = create_mcp_server(service)
            call_entry = server.get_request_handler("tools/call")
            assert call_entry is not None

            try:
                # 1. 验证资产 A /health 探针
                health = await scoring_client.health(trace_id="trace-e2e-hlth01")
                assert health.status == "ok"
                assert health.model_loaded is True
                assert health.feature_count == 16

                # 2. 缺失原始月收入 + 高 debt_ratio（绝对月支出）端到端闭环：
                #    资产 A 按中位数 5400 填充推理，RedlineGuard 读原始 None 防误杀
                raw_missing_income = RawCreditFeatures(
                    decision_time=now,
                    feature_snapshot_time=now - timedelta(minutes=10),
                    revolving_utilization=0.18,
                    age=42,
                    past_due_30_59_days=0,
                    debt_ratio=2500.0,
                    monthly_income=None,
                    open_credit_lines=5,
                    past_due_90_plus_days=0,
                    real_estate_loans=1,
                    past_due_60_89_days=0,
                    num_dependents=1,
                )
                req_normal = ScoreRequest(
                    case_id="case-e2e-001",
                    trace_id="trace-e2e-0001",
                    features=raw_missing_income,
                    top_k_shap=5,
                )
                mcp_res = await call_entry.handler(
                    dummy_ctx,
                    CallToolRequestParams(
                        name=SCORE_TOOL_NAME,
                        arguments=req_normal.model_dump(mode="json"),
                    ),
                )
                assert mcp_res.is_error is False
                assert mcp_res.structured_content is not None

                score_resp = ScoreResponse.model_validate(mcp_res.structured_content)
                assert score_resp.derived_features.monthly_income == 5400.0
                assert len(score_resp.shap_top_factors) == 5

                redline_in = RedlineEvaluationInput.from_scoring_result(
                    raw_missing_income,
                    score_resp,
                )
                assert redline_in.raw_monthly_income is None
                verdict = redline_guard.evaluate(redline_in)
                assert verdict.metadata["dti_redline_evaluated"] is False
                assert verdict.metadata["model_version_mismatch"] is False

                # 3. 严重逾期（past_due_90_plus_days=3）必触发后置硬拒贷红线
                raw_severe = RawCreditFeatures(
                    decision_time=now,
                    feature_snapshot_time=now - timedelta(minutes=10),
                    revolving_utilization=0.92,
                    age=35,
                    past_due_30_59_days=2,
                    debt_ratio=0.95,
                    monthly_income=8000.0,
                    open_credit_lines=8,
                    past_due_90_plus_days=3,
                    real_estate_loans=0,
                    past_due_60_89_days=1,
                    num_dependents=1,
                )
                req_severe = ScoreRequest(
                    case_id="case-e2e-002",
                    trace_id="trace-e2e-0002",
                    features=raw_severe,
                    top_k_shap=5,
                )
                mcp_severe = await call_entry.handler(
                    dummy_ctx,
                    CallToolRequestParams(
                        name=SCORE_TOOL_NAME,
                        arguments=req_severe.model_dump(mode="json"),
                    ),
                )
                assert mcp_severe.is_error is False
                severe_score = ScoreResponse.model_validate(
                    mcp_severe.structured_content
                )
                severe_verdict = redline_guard.evaluate(
                    RedlineEvaluationInput.from_scoring_result(raw_severe, severe_score)
                )
                assert severe_verdict.action == "DENY"
                assert severe_verdict.reason_code == "HARD_REDLINE_REJECT"
                assert any(
                    r.startswith("PAST_DUE_90_PLUS_REJECT")
                    for r in severe_verdict.metadata["triggered_redlines"]
                )

                # 4. 时间穿越请求通过 MCP Server 必须被阻断为 is_error=True
                leak_payload = req_normal.model_dump(mode="json")
                leak_payload["trace_id"] = "trace-e2e-0003"
                leak_payload["features"]["feature_snapshot_time"] = (
                    now + timedelta(minutes=5)
                ).isoformat()
                leak_res = await call_entry.handler(
                    dummy_ctx,
                    CallToolRequestParams(
                        name=SCORE_TOOL_NAME,
                        arguments=leak_payload,
                    ),
                )
                assert leak_res.is_error is True
                err_block = cast(TextContent, leak_res.content[0])
                err_json = json.loads(err_block.text)
                assert err_json["reason_code"] == "MCP_SCORE_REQUEST_CONTRACT_INVALID"
            finally:
                await service.aclose()

    asyncio.run(_run())

    # 校验同一 trace_id 完整贯通四层组件审计链
    chain = [ev.component for ev in audit_logger.get_events_by_trace("trace-e2e-0001")]
    assert chain == [
        "input_guard",
        "mcp_envelope_guard",
        "scoring_client",
        "redline_guard",
    ]
