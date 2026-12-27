"""资产 A 确定性违约打分微服务异步 HTTP 客户端（超时、断路器、Trace 透传）。"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

import httpx
from pydantic import ValidationError

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import (
    RuntimeLimitsConfig,
    ScoringClientLimits,
)
from contracts.harness import GuardAction
from contracts.scoring import ScoreRequest, ScoreResponse, ScoringHealthResponse

DEFAULT_SCORING_BASE_URL = "http://127.0.0.1:8001"
TRACE_HEADER_NAME = "X-Trace-Id"
HEALTH_ENDPOINT = "/health"
SCORE_ENDPOINT = "/v1/score"
HTTP_OK = 200
HTTP_SERVER_ERROR_MIN = 500
MAX_ERROR_DETAIL_CHARS = 200
TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({502, 503, 504})

CircuitBreakerState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class ScoringClientError(RuntimeError):
    """功能说明：资产 A 打分微服务客户端基础异常。"""


class ScoringCircuitOpenError(ScoringClientError):
    """功能说明：断路器处于 OPEN 或探测占位状态时快速失败，阻断雪崩级联请求。"""


class ScoringTimeoutError(ScoringClientError):
    """功能说明：资产 A 请求连接或读取超时异常。"""


class ScoringTransportError(ScoringClientError):
    """功能说明：资产 A 网络传输层异常（连接拒绝、断连等）。"""


class ScoringHttpError(ScoringClientError):
    """功能说明：资产 A 返回非 2xx HTTP 状态码异常。"""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"Scoring service HTTP {status_code}: {detail}")


class ScoringResponseMismatchError(ScoringClientError):
    """功能说明：响应体非法或 trace_id / case_id / 响应头与请求不一致（防跨客串单）。"""


class ScoringClient:
    """
    功能说明：资产 B 调用资产 A（FastAPI 违约打分服务）的唯一 HTTP 客户端。
    严格遵守单向 DAG 依赖（不导入 services.credit_scoring_service），
    内置连接/读取超时、显式重试上限（默认 max_retries=0）、抗异步取消死锁的
    三态断路器，以及 X-Trace-Id 双向透传与跨客串单校验。
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        limits: ScoringClientLimits,
        audit_logger: StructuredAuditLogger | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """
        功能说明：初始化资产 A 异步 HTTP 客户端与三态断路器。

        参数：
            base_url (str | None): 资产 A 服务基址，默认读取 SCORING_SERVICE_BASE_URL。
            limits (ScoringClientLimits): 超时、重试与断路器阈值配置。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。
            http_client (httpx.AsyncClient | None): 可选外部托管的异步客户端。
            transport (httpx.AsyncBaseTransport | None): 可选传输层（Mock/ASGI）。
            trust_env (bool): 是否读取系统代理环境变量，默认 False 防劫持本地回环。
            clock (Callable[[], float]): 单调时钟源，支持测试注入确定性时间。

        异常：
            ValueError: base_url 非 http/https 协议时抛出。
        """
        resolved_url = (
            base_url
            or os.getenv("SCORING_SERVICE_BASE_URL")
            or DEFAULT_SCORING_BASE_URL
        ).rstrip("/")
        if not resolved_url.startswith(("http://", "https://")):
            msg = f"Invalid scoring service base_url: {resolved_url!r}"
            raise ValueError(msg)

        self._base_url = resolved_url
        self._limits = limits
        self._audit_logger = audit_logger
        self._clock = clock
        self._owns_client = http_client is None

        if http_client is not None:
            self._client = http_client
        else:
            timeout = httpx.Timeout(
                connect=limits.connect_timeout_seconds,
                read=limits.read_timeout_seconds,
                write=limits.read_timeout_seconds,
                pool=limits.connect_timeout_seconds,
            )
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=timeout,
                transport=transport,
                trust_env=trust_env,
            )

        self._breaker_lock = asyncio.Lock()
        self._breaker_state: CircuitBreakerState = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False

    @classmethod
    def from_runtime_limits_yaml(
        cls,
        path: str | Path,
        *,
        base_url: str | None = None,
        audit_logger: StructuredAuditLogger | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> ScoringClient:
        """
        功能说明：从 configs/runtime_limits.yaml 直接构造打分客户端实例。

        参数：
            path (str | Path): runtime_limits.yaml 配置文件路径。
            base_url (str | None): 可选资产 A 服务基址。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。
            http_client (httpx.AsyncClient | None): 可选外部异步客户端。
            transport (httpx.AsyncBaseTransport | None): 可选传输层。
            trust_env (bool): 是否信任环境代理，默认 False。
            clock (Callable[[], float]): 单调时钟源。

        返回：
            ScoringClient: 完成配置的异步客户端实例。
        """
        runtime_cfg = RuntimeLimitsConfig.from_yaml(path)
        return cls(
            base_url=base_url,
            limits=runtime_cfg.scoring_client,
            audit_logger=audit_logger,
            http_client=http_client,
            transport=transport,
            trust_env=trust_env,
            clock=clock,
        )

    @property
    def base_url(self) -> str:
        """功能说明：返回规范化后的资产 A 服务基础 URL。"""
        return self._base_url

    @property
    def limits(self) -> ScoringClientLimits:
        """功能说明：返回当前客户端生效的超时、重试与断路器限制配置。"""
        return self._limits

    @property
    def circuit_state(self) -> CircuitBreakerState:
        """功能说明：返回当前断路器实时视图（含恢复窗口到期后的 HALF_OPEN 视角）。"""
        if self._breaker_state == "OPEN" and self._opened_at is not None:
            elapsed = self._clock() - self._opened_at
            if elapsed >= self._limits.circuit_breaker_recovery_seconds:
                return "HALF_OPEN"
        return self._breaker_state

    @property
    def consecutive_failures(self) -> int:
        """功能说明：返回当前累计连续上游故障次数。"""
        return self._consecutive_failures

    async def __aenter__(self) -> ScoringClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """功能说明：关闭内部托管的 httpx.AsyncClient 连接池。"""
        if self._owns_client:
            await self._client.aclose()

    async def _acquire_breaker_permit(self) -> bool:
        """
        功能说明：校验断路器状态并获取调用许可。
        返回 True 表示本次调用为 HALF_OPEN 探测请求；若断路器阻断则抛异常。
        """
        async with self._breaker_lock:
            now = self._clock()
            if self._breaker_state == "OPEN":
                if self._opened_at is None:
                    self._opened_at = now
                elapsed = now - self._opened_at
                if elapsed < self._limits.circuit_breaker_recovery_seconds:
                    remaining = round(
                        self._limits.circuit_breaker_recovery_seconds - elapsed,
                        3,
                    )
                    msg = (
                        "Scoring circuit breaker is OPEN; retry after "
                        f"{remaining}s."
                    )
                    raise ScoringCircuitOpenError(msg)
                self._breaker_state = "HALF_OPEN"
                self._half_open_probe_in_flight = True
                return True

            if self._breaker_state == "HALF_OPEN":
                if self._half_open_probe_in_flight:
                    msg = (
                        "Scoring circuit breaker is HALF_OPEN with an active "
                        "probe in flight."
                    )
                    raise ScoringCircuitOpenError(msg)
                self._half_open_probe_in_flight = True
                return True

            return False

    async def _record_breaker_success(self, *, is_probe: bool) -> None:
        async with self._breaker_lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._breaker_state = "CLOSED"
            if is_probe:
                self._half_open_probe_in_flight = False

    async def _record_breaker_failure(self, *, is_probe: bool) -> None:
        async with self._breaker_lock:
            self._consecutive_failures += 1
            if is_probe:
                self._half_open_probe_in_flight = False
                self._breaker_state = "OPEN"
                self._opened_at = self._clock()
                return
            if self._consecutive_failures >= (
                self._limits.circuit_breaker_failure_threshold
            ):
                self._breaker_state = "OPEN"
                self._opened_at = self._clock()

    async def _release_probe_without_trip(self, *, is_probe: bool) -> None:
        """功能说明：4xx 等调用方错误不触发上游断路器，但须释放 HALF_OPEN 探测锁。"""
        if not is_probe:
            return
        async with self._breaker_lock:
            self._half_open_probe_in_flight = False

    def _emit_audit(
        self,
        *,
        trace_id: str,
        case_id: str | None,
        action: GuardAction,
        reason_code: str,
        started: float,
    ) -> None:
        if self._audit_logger is None:
            return
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._audit_logger.log(
            trace_id=trace_id,
            case_id=case_id,
            component="scoring_client",
            action=action,
            reason_code=reason_code,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            body: Any = response.json()
            if isinstance(body, dict) and "detail" in body:
                return str(body["detail"])
        except ValueError:
            pass
        text = response.text.strip()
        return text[:MAX_ERROR_DETAIL_CHARS] if text else f"HTTP {response.status_code}"

    async def health(
        self,
        *,
        trace_id: str | None = None,
    ) -> ScoringHealthResponse:
        """
        功能说明：调用资产 A GET /health 探针并返回强类型健康状态。

        参数：
            trace_id (str | None): 可选链路追踪 ID，写入 X-Trace-Id 请求头。

        返回：
            ScoringHealthResponse: 校验通过的健康状态响应对象。

        异常：
            ScoringTimeoutError: 请求超时时抛出。
            ScoringTransportError: 传输层异常时抛出。
            ScoringHttpError: 返回非 200 状态码时抛出。
            ScoringResponseMismatchError: 响应体不符合健康契约时抛出。
        """
        headers: dict[str, str] = {}
        if trace_id is not None:
            headers[TRACE_HEADER_NAME] = trace_id

        try:
            response = await self._client.get(HEALTH_ENDPOINT, headers=headers)
        except httpx.TimeoutException as exc:
            msg = f"Scoring health check timed out: {exc}"
            raise ScoringTimeoutError(msg) from exc
        except httpx.HTTPError as exc:
            msg = f"Scoring health check transport error: {exc}"
            raise ScoringTransportError(msg) from exc

        if response.status_code != HTTP_OK:
            raise ScoringHttpError(
                response.status_code,
                self._extract_error_detail(response),
            )

        try:
            payload: Any = response.json()
            return ScoringHealthResponse.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            msg = f"Invalid ScoringHealthResponse payload: {exc}"
            raise ScoringResponseMismatchError(msg) from exc

    async def _post_with_retries(
        self,
        *,
        request: ScoreRequest,
        is_probe: bool,
        started: float,
    ) -> httpx.Response:
        """功能说明：按 max_retries 发起 POST /v1/score 并处理超时与传输异常。"""
        payload_json = request.model_dump(mode="json")
        headers = {TRACE_HEADER_NAME: request.trace_id}
        max_attempts = 1 + (0 if is_probe else self._limits.max_retries)

        for attempt in range(max_attempts):
            try:
                response = await self._client.post(
                    SCORE_ENDPOINT,
                    json=payload_json,
                    headers=headers,
                )
            except httpx.TimeoutException as exc:
                if attempt + 1 < max_attempts:
                    continue
                await self._record_breaker_failure(is_probe=is_probe)
                self._emit_audit(
                    trace_id=request.trace_id,
                    case_id=request.case_id,
                    action="DENY",
                    reason_code="SCORING_CLIENT_TIMEOUT",
                    started=started,
                )
                msg = f"Scoring request timed out: {exc}"
                raise ScoringTimeoutError(msg) from exc
            except httpx.HTTPError as exc:
                if attempt + 1 < max_attempts:
                    continue
                await self._record_breaker_failure(is_probe=is_probe)
                self._emit_audit(
                    trace_id=request.trace_id,
                    case_id=request.case_id,
                    action="DENY",
                    reason_code="SCORING_CLIENT_TRANSPORT_ERROR",
                    started=started,
                )
                msg = f"Scoring request transport error: {exc}"
                raise ScoringTransportError(msg) from exc

            if (
                response.status_code in TRANSIENT_HTTP_STATUS_CODES
                and attempt + 1 < max_attempts
            ):
                continue
            return response

        msg = "Unreachable scoring retry loop termination."
        raise ScoringClientError(msg)

    async def _validate_score_http_response(
        self,
        *,
        request: ScoreRequest,
        response: httpx.Response,
        is_probe: bool,
        started: float,
    ) -> ScoreResponse:
        """功能说明：校验 HTTP 状态码、响应头 X-Trace-Id、响应体契约及防跨客串单。"""
        if response.status_code >= HTTP_SERVER_ERROR_MIN:
            await self._record_breaker_failure(is_probe=is_probe)
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="SCORING_CLIENT_UPSTREAM_5XX",
                started=started,
            )
            raise ScoringHttpError(
                response.status_code,
                self._extract_error_detail(response),
            )

        if response.status_code != HTTP_OK:
            await self._release_probe_without_trip(is_probe=is_probe)
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="SCORING_CLIENT_CLIENT_4XX",
                started=started,
            )
            raise ScoringHttpError(
                response.status_code,
                self._extract_error_detail(response),
            )

        resp_trace_header = response.headers.get(TRACE_HEADER_NAME)
        if resp_trace_header is not None and resp_trace_header != request.trace_id:
            await self._record_breaker_failure(is_probe=is_probe)
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="SCORING_CLIENT_RESPONSE_MISMATCH",
                started=started,
            )
            msg = (
                f"Response header {TRACE_HEADER_NAME} mismatch: expected "
                f"{request.trace_id!r}, got {resp_trace_header!r}."
            )
            raise ScoringResponseMismatchError(msg)

        try:
            raw_data: Any = response.json()
            score_resp = ScoreResponse.model_validate(raw_data)
        except (ValueError, ValidationError) as exc:
            await self._record_breaker_failure(is_probe=is_probe)
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="SCORING_CLIENT_INVALID_RESPONSE",
                started=started,
            )
            msg = f"Invalid ScoreResponse payload from asset A: {exc}"
            raise ScoringResponseMismatchError(msg) from exc

        # 金融防串单核验：响应的 trace_id 与 case_id 必须严格匹配请求
        if (
            score_resp.trace_id != request.trace_id
            or score_resp.case_id != request.case_id
        ):
            await self._record_breaker_failure(is_probe=is_probe)
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="SCORING_CLIENT_RESPONSE_MISMATCH",
                started=started,
            )
            msg = (
                "ScoreResponse identity mismatch: expected "
                f"(case_id={request.case_id}, trace_id={request.trace_id}), "
                f"got (case_id={score_resp.case_id}, "
                f"trace_id={score_resp.trace_id})."
            )
            raise ScoringResponseMismatchError(msg)

        return score_resp

    async def score(self, request: ScoreRequest) -> ScoreResponse:
        """
        功能说明：向资产 A POST /v1/score 发起确定性违约打分请求。
        强制遵循 max_retries（默认 0，无隐式重试）、断路器熔断、X-Trace-Id
        双向透传及防跨客串单核验；并在协程被取消时无条件释放 HALF_OPEN 探测锁。

        参数：
            request (ScoreRequest): 经强类型校验的打分请求。

        返回：
            ScoreResponse: 资产 A 返回的确定性 PD、阈值判定与 SHAP 归因响应。

        异常：
            ScoringCircuitOpenError: 断路器熔断或探测占位时抛出。
            ScoringTimeoutError: 请求超时时抛出。
            ScoringTransportError: 网络传输异常时抛出。
            ScoringHttpError: 上游返回非 200 状态码时抛出。
            ScoringResponseMismatchError: 响应契约非法或跨客串单时抛出。
        """
        started = time.perf_counter()
        try:
            is_probe = await self._acquire_breaker_permit()
        except ScoringCircuitOpenError:
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="SCORING_CLIENT_CIRCUIT_OPEN",
                started=started,
            )
            raise

        probe_settled = False
        try:
            response = await self._post_with_retries(
                request=request,
                is_probe=is_probe,
                started=started,
            )
            score_resp = await self._validate_score_http_response(
                request=request,
                response=response,
                is_probe=is_probe,
                started=started,
            )
            await self._record_breaker_success(is_probe=is_probe)
            probe_settled = True
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="ALLOW",
                reason_code="SCORING_CLIENT_OK",
                started=started,
            )
            return score_resp
        except ScoringClientError:
            probe_settled = True
            raise
        finally:
            # 防止 asyncio.CancelledError 或未预期异常导致 HALF_OPEN 探测锁永久死锁
            if is_probe and not probe_settled:
                self._half_open_probe_in_flight = False
