"""基于 mcp==2.3.0 的资产 A 信用违约打分 MCP Server 与锁文件回填入口。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)
from pydantic import ValidationError

from agent_core.clients.scoring_client import ScoringClient, ScoringClientError
from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import McpToolLockFile, ToolLockEntry
from agent_core.harness.input_guard import InputGuard
from agent_core.harness.mcp_envelope_guard import (
    McpEnvelopeGuard,
    McpToolCallRequest,
    McpToolDefinition,
    build_tool_lock_entry,
    compute_canonical_schema_sha256,
    compute_input_schema_sha256,
)
from contracts.harness import CallerContext, GuardrailResult
from contracts.scoring import ScoreRequest, ScoreResponse

SERVER_NAME = "finrisk-credit-scoring-mcp"
SCORE_TOOL_NAME = "score_credit_application"
SCORE_TOOL_VERSION = "0.1.0"
SCORE_TOOL_DESCRIPTION = (
    "调用资产 A 确定性风控违约打分微服务，返回 PD、风险分层与 SHAP 归因"
)

DEFAULT_LOCK_FILE = Path("configs/mcp_tool_hashes.lock.json")
DEFAULT_RUNTIME_LIMITS_FILE = Path("configs/runtime_limits.yaml")
DEFAULT_SERVICE_CALLER_ID = "mcp-service-account"
MIN_TRACE_ID_LENGTH = 8
MAX_TRACE_ID_LENGTH = 64

# 防止外部恶意将明文身份证/手机号/邮箱塞入 case_id 污染审计日志或触发未捕获异常
_RAW_PII_IN_ID_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
    r"|(?<!\d)1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


class McpToolBlockedError(PermissionError):
    """功能说明：MCP 工具调用被 Harness 鉴权或安全信封护栏阻断（DENY/HITL）。"""

    def __init__(self, guardrail_result: GuardrailResult) -> None:
        self.guardrail_result = guardrail_result
        super().__init__(
            f"[{guardrail_result.action}] {guardrail_result.guard_name}/"
            f"{guardrail_result.reason_code}: {guardrail_result.message}"
        )


class McpToolValidationError(ValueError):
    """功能说明：MCP 工具调用参数未通过领域 Pydantic 契约校验（如裸时间或时间穿越）。"""


def build_score_mcp_tool() -> Tool:
    """
    功能说明：构造与 contracts/scoring.py 强绑定的官方 mcp.types.Tool 定义。
    使用 by_alias=False 统一暴露规范 snake_case 字段，避免旧版连字符列名污染契约。

    返回：
        Tool: 官方 mcp==2.3.0 Tool 定义对象。
    """
    return Tool(
        name=SCORE_TOOL_NAME,
        description=SCORE_TOOL_DESCRIPTION,
        input_schema=ScoreRequest.model_json_schema(by_alias=False),
        output_schema=ScoreResponse.model_json_schema(),
    )


def build_score_tool_definition() -> McpToolDefinition:
    """
    功能说明：通过 McpToolDefinition.from_mcp_tool 适配官方 Tool 对象，
    确保锁文件与运行态校验使用完全一致的指纹口径。

    返回：
        McpToolDefinition: 强类型工具定义对象。
    """
    return McpToolDefinition.from_mcp_tool(build_score_mcp_tool())


def pin_tool_lock_file(
    lock_path: str | Path = DEFAULT_LOCK_FILE,
    *,
    tool_def: McpToolDefinition | None = None,
    version: str = SCORE_TOOL_VERSION,
) -> ToolLockEntry:
    """
    功能说明：为 score_credit_application 计算真实双指纹（canonical_schema_sha256
    与 input_schema_sha256）并原子化写回 configs/mcp_tool_hashes.lock.json。

    参数：
        lock_path (str | Path): MCP 哈希锁文件路径。
        tool_def (McpToolDefinition | None): 可选自定义工具定义。
        version (str): 工具语义版本号。

    返回：
        ToolLockEntry: 已写入锁文件的双指纹锁定条目。
    """
    path = Path(lock_path)
    lock_file = McpToolLockFile.from_json(path)
    active_def = tool_def or build_score_tool_definition()

    existing = lock_file.tools.get(active_def.name)
    side_effect_level = (
        existing.side_effect_level if existing is not None else "READ_ONLY"
    )
    allow_auto_retry = existing.allow_auto_retry if existing is not None else False

    new_entry = build_tool_lock_entry(
        active_def,
        version=version,
        side_effect_level=side_effect_level,
        allow_auto_retry=allow_auto_retry,
    )

    updated_tools = dict(lock_file.tools)
    updated_tools[active_def.name] = new_entry
    updated_lock = McpToolLockFile(
        lock_version=lock_file.lock_version,
        hash_algorithm=lock_file.hash_algorithm,
        policy=lock_file.policy,
        tools=updated_tools,
    )
    serialized = json.dumps(
        updated_lock.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
    )
    path.write_text(serialized + "\n", encoding="utf-8")
    return new_entry


def verify_tool_lock_file(
    lock_path: str | Path = DEFAULT_LOCK_FILE,
    *,
    tool_def: McpToolDefinition | None = None,
) -> bool:
    """
    功能说明：校验锁文件中的双指纹是否与当前代码实时生成的 Tool 定义完全一致。

    参数：
        lock_path (str | Path): MCP 哈希锁文件路径。
        tool_def (McpToolDefinition | None): 可选自定义工具定义。

    返回：
        bool: 双指纹均合法且完全匹配时返回 True，否则返回 False。
    """
    lock_file = McpToolLockFile.from_json(lock_path)
    active_def = tool_def or build_score_tool_definition()
    entry = lock_file.tools.get(active_def.name)
    if entry is None or not entry.is_valid_sha256:
        return False
    expected_canonical = compute_canonical_schema_sha256(active_def)
    expected_input = compute_input_schema_sha256(active_def.input_schema)
    return (
        entry.canonical_schema_sha256 == expected_canonical
        and entry.input_schema_sha256 == expected_input
    )


def _extract_audit_ids(arguments: dict[str, Any]) -> tuple[str, str | None, bool]:
    """
    功能说明：安全提取 trace_id 与 case_id 供审计落盘。
    若检测到 case_id 疑似包含未脱敏明文 PII，返回 (trace_id, None, True) 阻断入日志。
    """
    raw_trace = arguments.get("trace_id")
    if (
        isinstance(raw_trace, str)
        and MIN_TRACE_ID_LENGTH <= len(raw_trace) <= MAX_TRACE_ID_LENGTH
    ):
        trace_id = raw_trace
    else:
        trace_id = f"mcp-fallback-{uuid4().hex[:12]}"

    raw_case = arguments.get("case_id")
    if isinstance(raw_case, str) and raw_case.strip():
        if _RAW_PII_IN_ID_RE.search(raw_case):
            return trace_id, None, True
        return trace_id, raw_case, False
    return trace_id, None, False


class CreditScoringMcpService:
    """
    功能说明：将 Harness 安全壳（InputGuard + McpEnvelopeGuard）与资产 A
    异步 HTTP 客户端（ScoringClient）串联为可单测、可审计的 MCP 工具执行服务。
    """

    def __init__(
        self,
        *,
        scoring_client: ScoringClient,
        envelope_guard: McpEnvelopeGuard,
        input_guard: InputGuard | None = None,
        tool_definition: McpToolDefinition | None = None,
        audit_logger: StructuredAuditLogger | None = None,
        default_caller_id: str = DEFAULT_SERVICE_CALLER_ID,
    ) -> None:
        """
        功能说明：初始化 MCP 信用打分执行服务。

        参数：
            scoring_client (ScoringClient): 资产 A 异步 HTTP 打分客户端。
            envelope_guard (McpEnvelopeGuard): MCP 双指纹与参数信封护栏。
            input_guard (InputGuard | None): 可选前置工具白名单鉴权护栏。
            tool_definition (McpToolDefinition | None): 工具定义，默认自动构造。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。
            default_caller_id (str): 未显式传 caller 时使用的最小权限服务账号 ID。
        """
        self._scoring_client = scoring_client
        self._envelope_guard = envelope_guard
        self._input_guard = input_guard
        self._tool_definition = tool_definition or build_score_tool_definition()
        self._audit_logger = audit_logger
        self._default_caller_id = default_caller_id

    @classmethod
    def from_configs(
        cls,
        *,
        runtime_limits_path: str | Path | None = None,
        lock_file_path: str | Path | None = None,
        scoring_base_url: str | None = None,
        audit_log_path: str | Path | None = None,
        pin_schema_cache: bool = True,
    ) -> CreditScoringMcpService:
        """
        功能说明：从配置文件与环境变量组装完整的 MCP 打分服务实例。

        参数：
            runtime_limits_path (str | Path | None): runtime_limits.yaml 路径。
            lock_file_path (str | Path | None): mcp_tool_hashes.lock.json 路径。
            scoring_base_url (str | None): 资产 A 服务 URL。
            audit_log_path (str | Path | None): 审计 JSONL 落盘路径。
            pin_schema_cache (bool): 是否启动期绑定本地已批准 inputSchema 缓存。

        返回：
            CreditScoringMcpService: 完整装配后的服务实例。
        """
        resolved_limits = Path(
            runtime_limits_path
            or os.getenv("RUNTIME_LIMITS_FILE")
            or DEFAULT_RUNTIME_LIMITS_FILE
        )
        resolved_lock = Path(
            lock_file_path
            or os.getenv("MCP_LOCK_FILE")
            or DEFAULT_LOCK_FILE
        )
        resolved_audit_env = os.getenv("AUDIT_LOG_PATH")
        resolved_audit = audit_log_path or (
            Path(resolved_audit_env) if resolved_audit_env else None
        )

        audit_logger = StructuredAuditLogger(log_path=resolved_audit)
        tool_def = build_score_tool_definition()
        approved_cache = (
            {tool_def.name: tool_def.input_schema} if pin_schema_cache else None
        )
        envelope_guard = McpEnvelopeGuard.from_json(
            resolved_lock,
            approved_input_schemas=approved_cache,
            audit_logger=audit_logger,
        )
        input_guard = InputGuard(audit_logger=audit_logger)
        scoring_client = ScoringClient.from_runtime_limits_yaml(
            resolved_limits,
            base_url=scoring_base_url,
            audit_logger=audit_logger,
        )
        return cls(
            scoring_client=scoring_client,
            envelope_guard=envelope_guard,
            input_guard=input_guard,
            tool_definition=tool_def,
            audit_logger=audit_logger,
        )

    @property
    def tool_definition(self) -> McpToolDefinition:
        """功能说明：返回当前服务绑定的强类型 MCP 工具定义。"""
        return self._tool_definition

    async def aclose(self) -> None:
        """功能说明：关闭底层 ScoringClient 连接池。"""
        await self._scoring_client.aclose()

    def _build_default_caller(self, trace_id: str) -> CallerContext:
        """功能说明：为 MCP stdio/默认协议入口构造最小权限 service_account 上下文。"""
        return CallerContext(
            caller_id=self._default_caller_id,
            role="service_account",
            allowed_tools=frozenset({self._tool_definition.name}),
            trace_id=trace_id,
        )

    async def invoke_score_application(
        self,
        arguments: dict[str, Any],
        *,
        caller: CallerContext | None = None,
        retry_attempt: int = 0,
        observed_tool: McpToolDefinition | None = None,
    ) -> ScoreResponse:
        """
        功能说明：执行“PII 标识防泄露 -> 最小权限鉴权 -> MCP 双指纹与参数信封校验
        -> ScoreRequest 领域防穿越校验 -> 资产 A HTTP 打分”全链路安全闭环。

        参数：
            arguments (dict[str, Any]): MCP 工具调用参数字典。
            caller (CallerContext | None): 调用方上下文；为空时降级为最小权限服务账号。
            retry_attempt (int): 当前重试次数（0 表示首次调用）。
            observed_tool (McpToolDefinition | None): 运行态观测的工具定义。

        返回：
            ScoreResponse: 资产 A 返回的确定性违约概率与 SHAP 归因响应。

        异常：
            McpToolBlockedError: 被 PII 检查、鉴权或 MCP 安全信封阻断时抛出。
            McpToolValidationError: 未通过 ScoreRequest 领域契约校验时抛出。
            ScoringClientError: 下游资产 A 通信、超时或熔断失败时抛出。
        """
        started = time.perf_counter()
        active_tool = observed_tool or self._tool_definition
        trace_id, case_id, pii_in_case_id = _extract_audit_ids(arguments)

        if pii_in_case_id:
            blocked = GuardrailResult(
                action="DENY",
                guard_name="credit_scoring_mcp",
                reason_code="MCP_RAW_PII_IN_CASE_ID",
                message="case_id must be tokenized and must not contain raw PII.",
                metadata={"tool_name": active_tool.name},
            )
            if self._audit_logger is not None:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self._audit_logger.log(
                    trace_id=trace_id,
                    case_id=None,
                    component="credit_scoring_mcp",
                    action="DENY",
                    reason_code=blocked.reason_code,
                    pii_redacted_flag=True,
                    latency_ms=latency_ms,
                )
            raise McpToolBlockedError(blocked)

        if self._input_guard is not None:
            effective_caller = caller or self._build_default_caller(trace_id)
            auth_res = self._input_guard.authorize_tool(
                effective_caller,
                active_tool.name,
                case_id=case_id,
            )
            if auth_res.action != "ALLOW":
                raise McpToolBlockedError(auth_res)

        guard_res = self._envelope_guard.verify_call(
            McpToolCallRequest(
                trace_id=trace_id,
                case_id=case_id,
                observed_tool=active_tool,
                arguments=arguments,
                retry_attempt=retry_attempt,
            ),
        )
        if guard_res.action != "ALLOW":
            raise McpToolBlockedError(guard_res)

        try:
            score_request = ScoreRequest.model_validate(arguments)
        except ValidationError as exc:
            if self._audit_logger is not None:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self._audit_logger.log(
                    trace_id=trace_id,
                    case_id=case_id,
                    component="credit_scoring_mcp",
                    action="DENY",
                    reason_code="MCP_SCORE_REQUEST_CONTRACT_INVALID",
                    latency_ms=latency_ms,
                )
            msg = f"Invalid ScoreRequest contract payload: {exc}"
            raise McpToolValidationError(msg) from exc

        return await self._scoring_client.score(score_request)


def _build_mcp_error_result(
    *,
    reason_code: str,
    message: str,
    action: str = "DENY",
) -> CallToolResult:
    """功能说明：构造符合 MCP 协议规范的结构化错误结果（is_error=True，不泄露堆栈）。"""
    payload = {
        "error": True,
        "action": action,
        "reason_code": reason_code,
        "message": message,
    }
    return CallToolResult(
        content=[
            TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))
        ],
        is_error=True,
    )


def create_mcp_server(service: CreditScoringMcpService) -> Server[Any]:
    """
    功能说明：基于 mcp==2.3.0 回调注入机制创建标准 MCP Server，
    暴露 score_credit_application 工具并将受控异常转换为结构化 is_error=True 响应。

    参数：
        service (CreditScoringMcpService): 已组装护栏与打分客户端的服务实例。

    返回：
        Server[Any]: 完成 on_list_tools / on_call_tool 绑定的 MCP Server 实例。
    """
    mcp_tool = build_score_mcp_tool()

    async def handle_list_tools(
        _ctx: ServerRequestContext[Any],
        _params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        return ListToolsResult(tools=[mcp_tool])

    async def handle_call_tool(
        _ctx: ServerRequestContext[Any],
        params: CallToolRequestParams,
    ) -> CallToolResult:
        if params.name != SCORE_TOOL_NAME:
            return _build_mcp_error_result(
                reason_code="MCP_UNKNOWN_TOOL",
                message=f"Unknown MCP tool: '{params.name}'",
            )
        try:
            score_response = await service.invoke_score_application(
                dict(params.arguments or {}),
            )
        except McpToolBlockedError as exc:
            return _build_mcp_error_result(
                reason_code=exc.guardrail_result.reason_code,
                message=exc.guardrail_result.message,
                action=exc.guardrail_result.action,
            )
        except McpToolValidationError as exc:
            return _build_mcp_error_result(
                reason_code="MCP_SCORE_REQUEST_CONTRACT_INVALID",
                message=str(exc),
            )
        except ScoringClientError as exc:
            return _build_mcp_error_result(
                reason_code="MCP_SCORING_UPSTREAM_ERROR",
                message=str(exc),
            )

        text_block = TextContent(
            type="text",
            text=score_response.model_dump_json(),
        )
        structured = score_response.model_dump(mode="json")
        return CallToolResult(
            content=[text_block],
            structured_content=structured,
            is_error=False,
        )

    return Server(
        SERVER_NAME,
        version=SCORE_TOOL_VERSION,
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
    )


async def _run_stdio_server(
    *,
    runtime_limits_path: Path | None,
    lock_file_path: Path | None,
    scoring_base_url: str | None,
) -> None:
    service = CreditScoringMcpService.from_configs(
        runtime_limits_path=runtime_limits_path,
        lock_file_path=lock_file_path,
        scoring_base_url=scoring_base_url,
    )
    server = create_mcp_server(service)
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        await service.aclose()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FinRisk 资产 A 确定性风控打分 MCP Server 与锁文件工具",
    )
    parser.add_argument(
        "--pin-lock",
        action="store_true",
        help="计算并回填 score_credit_application 真实双指纹到锁文件后退出",
    )
    parser.add_argument(
        "--check-lock",
        action="store_true",
        help="校验锁文件双指纹是否与当前代码契约一致（不一致返回非 0）",
    )
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=DEFAULT_LOCK_FILE,
        help="MCP 哈希锁文件路径",
    )
    parser.add_argument(
        "--runtime-limits",
        type=Path,
        default=DEFAULT_RUNTIME_LIMITS_FILE,
        help="运行时安全上限配置文件路径",
    )
    parser.add_argument(
        "--scoring-base-url",
        type=str,
        default=None,
        help="资产 A 打分服务 URL（默认读取 SCORING_SERVICE_BASE_URL）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """功能说明：CLI 入口，支持 --pin-lock 回填、--check-lock 验签与 stdio 启动。"""
    args = _parse_args(argv)
    if args.pin_lock:
        entry = pin_tool_lock_file(args.lock_file)
        print(
            json.dumps(
                {
                    "tool": SCORE_TOOL_NAME,
                    "lock_file": str(args.lock_file),
                    "canonical_schema_sha256": entry.canonical_schema_sha256,
                    "input_schema_sha256": entry.input_schema_sha256,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if args.check_lock:
        if not verify_tool_lock_file(args.lock_file):
            raise SystemExit(
                f"MCP lock verification failed for '{SCORE_TOOL_NAME}' "
                f"in {args.lock_file}."
            )
        print(f"MCP lock verified: {SCORE_TOOL_NAME} ({args.lock_file})")
        return

    asyncio.run(
        _run_stdio_server(
            runtime_limits_path=args.runtime_limits,
            lock_file_path=args.lock_file,
            scoring_base_url=args.scoring_base_url,
        )
    )


if __name__ == "__main__":
    main()
