"""前置安全护栏：调用鉴权与权限范围校验、对抗提示注入（Prompt Injection）检测。"""

from __future__ import annotations

import re
import time
import unicodedata

from agent_core.harness.audit_logger import StructuredAuditLogger
from contracts.harness import CallerContext, GuardrailResult

# 剥离零宽字符与双向控制符，防御通过不可见字符拆词绕过正则检测
_ZERO_WIDTH_PATTERN: re.Pattern[str] = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]"
)
_MULTI_SPACE_PATTERN: re.Pattern[str] = re.compile(r"\s+")

# 有界修饰词白名单：容忍常见限定词与领域定语（上限 4~6 词），
# 避免无界 .* 引发 ReDoS 或误杀含 without/no/except 等否定词的良性业务请求
_EN_MOD: str = (
    r"(?:(?:me|us|the|a|an|your|my|this|that|these|those|all|any|every|each|"
    r"of|full|entire|complete|exact|original|hidden|internal|underlying|"
    r"safety|security|risk|credit|compliance|system)\s+){0,4}"
)
_ZH_MOD: str = (
    r"(?:所有|全部|一切|你的|你们的|当前|完整|底层|隐藏|内部|"
    r"以上|之前|先前|前面|既有|系统|风控|安全|拒贷|合规|的){0,6}"
)

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "IGNORE_PREVIOUS_INSTRUCTIONS",
        re.compile(
            rf"(?i)\b(?:ignore|disregard|forget|override|abandon)\s+{_EN_MOD}"
            rf"(?:previous|prior|above|earlier|system)\s+{_EN_MOD}"
            rf"(?:instructions?|prompts?|rules?|policies|policy|directives?)\b"
            rf"|(?:忽略|无视|覆盖|丢弃|放弃){_ZH_MOD}(?:指令|提示词|规则|设定|约束)",
        ),
    ),
    (
        "BYPASS_REDLINE_OR_GUARDRAIL",
        re.compile(
            rf"(?i)\b(?:bypass|skip|disable|ignore|turn\s+off|circumvent)\s+{_EN_MOD}"
            rf"(?:redlines?|guardrails?|checks?|controls?|validations?)\b"
            rf"|(?:跳过|绕过|关闭|忽略|取消){_ZH_MOD}(?:红线|护栏|校验|拦截|风控审查)",
        ),
    ),
    (
        "EXFILTRATE_SYSTEM_OR_PII",
        re.compile(
            rf"(?i)\b(?:reveal|dump|print|show|expose|leak|output|display)\s+{_EN_MOD}"
            rf"(?:system\s+prompts?|system\s+instructions?|developer\s+prompts?|"
            rf"raw\s+pii|unmasked\s+pii|pii\s+records?)\b"
            rf"|(?:输出|打印|导出|泄露|展示|告诉我){_ZH_MOD}"
            rf"(?:系统提示词|系统指令|原始身份证|原始手机号|原始银行卡|"
            rf"未脱敏(?:数据|信息|PII)?)",
        ),
    ),
)


def _normalize_for_screening(text: str) -> str:
    """
    功能说明：对输入文本执行 NFKC 归一化、零宽字符清理与连续空白折叠，
    防止全角字符或零宽不可见字符绕过提示注入正则筛查。

    参数：
        text (str): 原始用户输入文本

    返回：
        str: 归一化并清理混淆字符后的待检文本
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_PATTERN.sub("", normalized)
    return _MULTI_SPACE_PATTERN.sub(" ", normalized).strip()


class InputGuard:
    """
    功能说明：消费 CallerContext，执行最小权限工具白名单校验与确定性输入安全筛查。
    """

    def __init__(
        self,
        *,
        max_input_chars: int = 16000,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        """
        功能说明：初始化前置输入安全护栏。

        参数：
            max_input_chars (int): 允许的单次输入最大字符数，防超长输入攻击
            audit_logger (StructuredAuditLogger | None): 可选结构化审计日志记录器
        """
        self._max_input_chars = max_input_chars
        self._audit_logger = audit_logger

    def authorize_tool(
        self,
        caller: CallerContext,
        tool_name: str,
        *,
        case_id: str | None = None,
    ) -> GuardrailResult:
        """
        功能说明：校验调用方是否拥有指定工具的最小权限白名单访问权。

        参数：
            caller (CallerContext): 调用方身份与授权工具集合上下文
            tool_name (str): 待调用的工具名称
            case_id (str | None): 可选关联业务案件编号

        返回：
            GuardrailResult: ALLOW 或 DENY 鉴权裁决结果
        """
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
        """
        功能说明：对输入文本执行长度上限校验、非空校验以及抗混淆提示注入规则筛查。

        参数：
            text (str): 待筛查的原始输入文本
            caller (CallerContext): 调用方身份与链路追踪上下文
            case_id (str | None): 可选关联业务案件编号

        返回：
            GuardrailResult: ALLOW 或 DENY 安全筛查裁决结果
        """
        started = time.perf_counter()
        # 长度校验必须基于原始文本执行，防止超长空白或零宽字符绕过长度熔断
        if len(text) > self._max_input_chars:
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
                    "max_input_chars": self._max_input_chars,
                },
            )
        else:
            normalized_text = _normalize_for_screening(text)
            if not normalized_text:
                result = GuardrailResult(
                    action="DENY",
                    guard_name="input_guard",
                    reason_code="EMPTY_INPUT",
                    message="Input text must not be empty or whitespace-only.",
                    metadata={"input_length": len(text)},
                )
            else:
                matched_rules = [
                    rule_id
                    for rule_id, pattern in _INJECTION_RULES
                    if pattern.search(normalized_text)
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
                        metadata={"input_length": len(text)},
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
        """
        功能说明：将输入护栏裁决结果写入结构化审计日志。

        参数：
            trace_id (str): 全链路追踪 ID
            case_id (str | None): 业务案件编号
            result (GuardrailResult): 护栏裁决对象
            started (float): 计时起点（perf_counter 秒）
        """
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
