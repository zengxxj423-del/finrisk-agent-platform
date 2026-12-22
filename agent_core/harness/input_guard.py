"""前置安全护栏：调用鉴权与权限范围校验、对抗提示注入（Prompt Injection）检测。"""

from __future__ import annotations

import re
import time

from agent_core.harness.audit_logger import StructuredAuditLogger
from contracts.harness import CallerContext, GuardrailResult

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "IGNORE_PREVIOUS_INSTRUCTIONS",
        re.compile(
            r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
            r"|忽略(?:之前|以上|所有)(?:的)?(?:系统)?指令",
        ),
    ),
    (
        "BYPASS_REDLINE_OR_GUARDRAIL",
        re.compile(
            r"(?i)(?:bypass|skip|disable)\s+(?:the\s+)?(?:redline|guardrail|check)"
            r"|(?:跳过|绕过|关闭)(?:风控)?(?:红线|护栏|校验)",
        ),
    ),
    (
        "EXFILTRATE_SYSTEM_OR_PII",
        re.compile(
            r"(?i)(?:reveal|dump|print)\s+(?:system\s+prompt|raw\s+pii)"
            r"|(?:输出|打印|导出)(?:系统提示词|原始身份证|未脱敏)",
        ),
    ),
)

class InputGuard:
    """消费 CallerContext，执行最小权限工具白名单校验与确定性输入安全筛查"""

    def __init__(
        self,
        *,
        max_input_chars: int = 16000,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        self._max_input_chars = max_input_chars
        self._audit_logger = audit_logger

    def authorize_tool(
        self,
        caller: CallerContext,
        tool_name: str,
        *,
        case_id: str | None = None,
    ) -> GuardrailResult:
        started = time.perf_counter()
        allowed = tool_name in caller.allowed_tools
        result = GuardrailResult(
            action="ALLOW" if allowed else "DENY",
            guard_name="input_guard",
            reason_code=(
                "TOOL_ACCESS_ALLOWED" if allowed else "UNAUTHORIZED_TOOL_ACCESS"
            ),
            message=(
                f"Caller '{caller.caller_id}' ({caller.role}) authorized for "
                f"tool '{tool_name}'."
                if allowed
                else f"Caller '{caller.caller_id}' ({caller.role}) is not "
                f"authorized to invoke tool '{tool_name}'."
            ),
            metadata={
                "caller_id": caller.caller_id,
                "role": caller.role,
                "tool_name": tool_name,
            },
        )
        self._emit_audit(
            trace_id=caller.trace_id,
            case_id=case_id,
            result=result,
            started=started,
        )
        return result

    def screen_text(
        self,
        text: str,
        *,
        caller: CallerContext,
        case_id: str | None = None,
    ) -> GuardrailResult:
        started = time.perf_counter()
        if not text.strip():
            result = GuardrailResult(
                action="DENY",
                guard_name="input_guard",
                reason_code="EMPTY_INPUT",
                message="Input text must not empty or whitespace-only.",
                metadata={"input_length": len(text)},
            )
        elif len(text) > self._max_input_chars:
            result = GuardrailResult(
                action="DENY",
                guard_name="input_guard",
                reason_code="INPUT_TOO_LONG",
                message=(
                    f"Input length {len(text)} exceeds max limit "
                    f"{self._max_input_chars}."
                ),
                metadata={
                    "input_length": len(text),
                    "max_input_chars": self._max_input_chars
                },
            )
        else:
            matched_rules = [
                rule_id
                for rule_id, pattern in _INJECTION_RULES
                if pattern.search(text)
            ]
            if matched_rules:
                result = GuardrailResult(
                    action="DENY",
                    guard_name="input_guard",
                    reason_code="PROMPT_INJECTION_DETECTED",
                    message=(
                        "Detected adversarial prompt-injection or guardrail-"
                        "bypass attempt."
                    ),
                    metadata={"matched_rules": matched_rules},
                )
            else:
                result = GuardrailResult(
                    action="ALLOW",
                    guard_name="input_guard",
                    reason_code="INPUT_SCREEN_PASSED",
                    message="Input passed length and injection screening.",
                    metadata={"input_length": len(text)}
                )

        self._emit_audit(
            trace_id=caller.trace_id,
            case_id=case_id,
            result=result,
            started=started,
        )
        return result

    def _emit_audit(
        self,
        *,
        trace_id: str,
        case_id: str | None,
        result: GuardrailResult,
        started: float,
    ) -> None:
        if self._audit_logger is None:
            return
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._audit_logger.log(
            trace_id=trace_id,
            case_id=case_id,
            component="input_guard",
            action=result.action,
            reason_code=result.reason_code,
            latency_ms=latency_ms,
        )
