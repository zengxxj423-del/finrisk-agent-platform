"""资产 A 异步打分客户端单元测试（超时、断路器、无隐式重试与防串单核验）。"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent_core.clients.scoring_client import (
    TRACE_HEADER_NAME,
    ScoringCircuitOpenError,
    ScoringClient,
    ScoringHttpError,
    ScoringResponseMismatchError,
    ScoringTimeoutError,
)
from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import ScoringClientLimits
from contracts.credit_features import FullCreditFeatureVector, RawCreditFeatures
from contracts.scoring import ScoreRequest, ScoreResponse, ShapFactor

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_LIMITS_PATH = REPO_ROOT / "configs" / "runtime_limits.yaml"


def _make_request(
    *,
    case_id: str = "case-sc-001",
    trace_id: str = "trace-sc-0001",
) -> ScoreRequest:
    return ScoreRequest(
        case_id=case_id,
        trace_id=trace_id,
        features=RawCreditFeatures(
            decision_time=datetime(2026, 12, 23, 12, 0, tzinfo=UTC),
            feature_snapshot_time=datetime(2026, 12, 23, 11, 55, tzinfo=UTC),
            revolving_utilization=0.35,
            age=34,
            past_due_30_59_days=0,
            debt_ratio=0.42,
            monthly_income=12000.0,
            open_credit_lines=6,
            past_due_90_plus_days=0,
            real_estate_loans=1,
            past_due_60_89_days=0,
            num_dependents=1,
        ),
        top_k_shap=3,
    )


def _make_response_payload(
    *,
    case_id: str = "case-sc-001",
    trace_id: str = "trace-sc-0001",
) -> dict[str, Any]:
    derived = FullCreditFeatureVector(
        revolving_utilization=0.35,
        age=34.0,
        past_due_30_59_days=0.0,
        debt_ratio=0.42,
        monthly_income=12000.0,
        open_credit_lines=6.0,
        past_due_90_plus_days=0.0,
        real_estate_loans=1.0,
        past_due_60_89_days=0.0,
        num_dependents=1.0,
        total_past_due_count=0.0,
        severe_delinquency_ratio=0.0,
        weighted_delinquency_score=0.0,
        max_delinquency_level=0,
        income_per_capita=6000.0,
        disposable_income_ratio=0.58,
    )
    resp = ScoreResponse(
        case_id=case_id,
        trace_id=trace_id,
        model_version="lgbm-16feat-v0.1.0",
        artifact_sha256="a" * 64,
        threshold_used=0.062795,
        pd_score=0.0412,
        model_high_risk_flag=False,
        derived_features=derived,
        shap_top_factors=[
            ShapFactor(
                feature_name="revolving_utilization",
                feature_value=0.35,
                shap_value=-0.12,
                direction="decreases_risk",
            ),
        ],
        latency_ms=4.5,
    )
    return resp.model_dump(mode="json")


def test_score_and_health_propagate_trace_id_and_validate_contracts() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers[request.url.path] = request.headers.get(TRACE_HEADER_NAME, "")
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_loaded": True,
                    "model_version": "lgbm-16feat-v0.1.0",
                    "feature_count": 16,
                },
            )
        if request.url.path == "/v1/score":
            return httpx.Response(200, json=_make_response_payload())
        return httpx.Response(404, json={"detail": "not found"})

    logger = StructuredAuditLogger()
    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with ScoringClient.from_runtime_limits_yaml(
            RUNTIME_LIMITS_PATH,
            base_url="http://127.0.0.1:8001",
            audit_logger=logger,
            transport=transport,
        ) as client:
            assert client.limits.max_retries == 0
            health = await client.health(trace_id="trace-hlth-001")
            assert health.status == "ok"
            assert health.feature_count == 16

            resp = await client.score(_make_request())
            assert resp.pd_score == pytest.approx(0.0412)
            assert resp.model_version == "lgbm-16feat-v0.1.0"

    asyncio.run(_run())
    assert seen_headers["/health"] == "trace-hlth-001"
    assert seen_headers["/v1/score"] == "trace-sc-0001"
    events = logger.get_events_by_trace("trace-sc-0001")
    assert len(events) == 1
    assert events[0].action == "ALLOW"
    assert events[0].reason_code == "SCORING_CLIENT_OK"


def test_default_max_retries_zero_does_not_retry_on_timeout_or_503() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ReadTimeout("simulated timeout")

    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with ScoringClient.from_runtime_limits_yaml(
            RUNTIME_LIMITS_PATH,
            transport=transport,
        ) as client:
            with pytest.raises(ScoringTimeoutError):
                await client.score(_make_request())

    asyncio.run(_run())
    assert call_count == 1


def test_circuit_breaker_opens_fast_fails_and_recovers_via_half_open() -> None:
    now_box = [100.0]
    upstream_healthy = False
    http_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if not upstream_healthy:
            return httpx.Response(503, json={"detail": "model unavailable"})
        return httpx.Response(200, json=_make_response_payload())

    limits = ScoringClientLimits(
        connect_timeout_seconds=1.0,
        read_timeout_seconds=2.0,
        max_retries=0,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_recovery_seconds=30.0,
    )
    logger = StructuredAuditLogger()
    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        nonlocal upstream_healthy
        async with ScoringClient(
            limits=limits,
            audit_logger=logger,
            transport=transport,
            clock=lambda: now_box[0],
        ) as client:
            # 连续 2 次 503 触发断路器 OPEN
            for _ in range(2):
                with pytest.raises(ScoringHttpError) as exc_info:
                    await client.score(_make_request())
                assert exc_info.value.status_code == 503
            assert client.circuit_state == "OPEN"
            assert http_calls == 2

            # 恢复窗口内必须快速失败，严禁触达下游 HTTP
            with pytest.raises(ScoringCircuitOpenError):
                await client.score(_make_request(trace_id="trace-open-001"))
            assert http_calls == 2

            # 推进时钟跨过恢复窗口 -> HALF_OPEN 探测成功 -> 恢复 CLOSED
            now_box[0] += 31.0
            assert client.circuit_state == "HALF_OPEN"
            upstream_healthy = True
            resp = await client.score(_make_request(trace_id="trace-sc-0001"))
            assert resp.case_id == "case-sc-001"
            assert client.circuit_state == "CLOSED"
            assert client.consecutive_failures == 0
            assert http_calls == 3

    asyncio.run(_run())
    open_events = logger.get_events_by_trace("trace-open-001")
    assert len(open_events) == 1
    assert open_events[0].reason_code == "SCORING_CLIENT_CIRCUIT_OPEN"


def test_client_4xx_does_not_trip_circuit_breaker() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "validation error"})

    limits = ScoringClientLimits(
        connect_timeout_seconds=1.0,
        read_timeout_seconds=2.0,
        max_retries=0,
        circuit_breaker_failure_threshold=1,
        circuit_breaker_recovery_seconds=30.0,
    )
    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with ScoringClient(limits=limits, transport=transport) as client:
            with pytest.raises(ScoringHttpError) as exc_info:
                await client.score(_make_request())
            assert exc_info.value.status_code == 422
            assert client.circuit_state == "CLOSED"
            assert client.consecutive_failures == 0

    asyncio.run(_run())


def test_response_identity_mismatch_blocked_to_prevent_cross_customer_mixup() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        # 模拟上游返回了另一个客户的 case_id
        return httpx.Response(
            200,
            json=_make_response_payload(
                case_id="case-other-999",
                trace_id="trace-sc-0001",
            ),
        )

    logger = StructuredAuditLogger()
    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with ScoringClient.from_runtime_limits_yaml(
            RUNTIME_LIMITS_PATH,
            audit_logger=logger,
            transport=transport,
        ) as client:
            with pytest.raises(ScoringResponseMismatchError, match="identity mismatch"):
                await client.score(_make_request())

    asyncio.run(_run())
    events = logger.get_events_by_trace("trace-sc-0001")
    assert len(events) == 1
    assert events[0].reason_code == "SCORING_CLIENT_RESPONSE_MISMATCH"


def test_response_trace_header_mismatch_is_blocked() -> None:
    """验证资产 A 响应头 X-Trace-Id 与请求不一致时被拦截并计入故障。"""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={TRACE_HEADER_NAME: "trace-wrong-999"},
            json=_make_response_payload(),
        )

    logger = StructuredAuditLogger()
    transport = httpx.MockTransport(handler)

    async def _run() -> None:
        async with ScoringClient.from_runtime_limits_yaml(
            RUNTIME_LIMITS_PATH,
            audit_logger=logger,
            transport=transport,
        ) as client:
            with pytest.raises(
                ScoringResponseMismatchError,
                match=TRACE_HEADER_NAME,
            ):
                await client.score(_make_request())
            assert client.consecutive_failures == 1

    asyncio.run(_run())
    events = logger.get_events_by_trace("trace-sc-0001")
    assert len(events) == 1
    assert events[0].reason_code == "SCORING_CLIENT_RESPONSE_MISMATCH"


def test_half_open_probe_cancellation_releases_probe_lock() -> None:
    """验证 HALF_OPEN 探测协程被外层取消时，探测锁自动释放且后续探测可正常恢复。"""
    now_box = [100.0]
    probe_started = asyncio.Event()
    mode = ["fail"]

    class _CancellableTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if mode[0] == "fail":
                return httpx.Response(503, json={"detail": "down"})
            if mode[0] == "hang":
                probe_started.set()
                await asyncio.sleep(10.0)
            return httpx.Response(200, json=_make_response_payload())

    limits = ScoringClientLimits(
        connect_timeout_seconds=1.0,
        read_timeout_seconds=5.0,
        max_retries=0,
        circuit_breaker_failure_threshold=1,
        circuit_breaker_recovery_seconds=30.0,
    )

    async def _run() -> None:
        async with ScoringClient(
            limits=limits,
            transport=_CancellableTransport(),
            clock=lambda: now_box[0],
        ) as client:
            # 1. 触发 OPEN
            with pytest.raises(ScoringHttpError):
                await client.score(_make_request())
            assert client.circuit_state == "OPEN"

            # 2. 推进至 HALF_OPEN 后发起探测并在中途取消
            now_box[0] += 31.0
            mode[0] = "hang"
            task = asyncio.create_task(client.score(_make_request()))
            await probe_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # 3. 探测锁必须已被释放，下一次探测能够成功将断路器恢复为 CLOSED
            mode[0] = "ok"
            resp = await client.score(_make_request())
            assert resp.case_id == "case-sc-001"
            assert client.circuit_state == "CLOSED"

    asyncio.run(_run())
