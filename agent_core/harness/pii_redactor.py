"""前置会话级 PII 脱敏器
（身份证/银行卡/手机号/邮箱占位映射，严禁原始 PII 写入 LLM 或日志）。
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from uuid import uuid4

from agent_core.harness.audit_logger import StructuredAuditLogger
from contracts.harness import RedactionResult

MIN_BANK_CARD_DIGITS = 16
MAX_BANK_CARD_DIGITS = 19
DEFAULT_VAULT_TTL_SECONDS = 1800.0  # 会话级明文映射默认 30 分钟自动失效
DEFAULT_MAX_VAULT_SESSIONS = 1024   # 内存中最大并发会话映射数，防 OOM
TOKEN_MAP_REF_HEX_LEN = 12

# 匹配顺序硬约束：18位身份证 -> 16-19位银行卡(含空格/横杠分组) -> 11位手机号 -> 邮箱
_CN_ID_CARD_RE = re.compile(
    r"(?<!\d)([1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?!\d)"
)
_BANK_CARD_RE = re.compile(
    r"(?<!\d)(\d{4}(?:[ -]?\d{4}){3}(?:[ -]?\d{1,3})?)(?!\d)"
)
_CN_MOBILE_RE = re.compile(
    r"(?<!\d)(1[3-9]\d[ -]?\d{4}[ -]?\d{4})(?!\d)"
)
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


def _passes_luhn(digits: str) -> bool:
    """
    功能说明：使用 Luhn（模 10）校验过滤普通 16-19 位数字订单号，降低银行卡误杀。

    参数：
        digits (str): 去除空格与连字符后的纯数字卡号字符串。

    返回：
        bool: 通过 Luhn 校验且长度在 16-19 位时返回 True。
    """
    if not digits.isdigit() or not (
        MIN_BANK_CARD_DIGITS <= len(digits) <= MAX_BANK_CARD_DIGITS
    ):
        return False
    total = 0
    for idx, ch in enumerate(digits[::-1]):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


class PiiRedactor:
    """
    功能说明：确定性前置 PII 脱敏器，提供带 TTL 自动过期与容量上限的内存级可逆映射，
    严禁任何原始明文落盘至日志或评测仓。
    """

    def __init__(
        self,
        audit_logger: StructuredAuditLogger | None = None,
        *,
        vault_ttl_seconds: float = DEFAULT_VAULT_TTL_SECONDS,
        max_vault_sessions: int = DEFAULT_MAX_VAULT_SESSIONS,
    ) -> None:
        """
        功能说明：初始化前置 PII 脱敏器。

        参数：
            audit_logger (StructuredAuditLogger | None): 可选审计日志记录器。
            vault_ttl_seconds (float): 内存明文映射过期时间（秒）。
            max_vault_sessions (int): 内存最多同时保留的会话映射数量。
        """
        self._audit_logger = audit_logger
        self._vault_ttl_seconds = vault_ttl_seconds
        self._max_vault_sessions = max_vault_sessions
        # 结构: token_map_ref -> (monotonic_expire_at, {placeholder: raw_value})
        self._session_vault: OrderedDict[str, tuple[float, dict[str, str]]] = (
            OrderedDict()
        )
        self._vault_lock = threading.Lock()

    def _evict_expired_and_overflow_locked(self, now: float) -> None:
        """功能说明：在持锁状态下清理过期映射并按 LRU 淘汰超限会话。"""
        expired_keys = [
            ref
            for ref, (expire_at, _) in self._session_vault.items()
            if expire_at <= now
        ]
        for ref in expired_keys:
            self._session_vault.pop(ref, None)

        while len(self._session_vault) >= self._max_vault_sessions:
            self._session_vault.popitem(last=False)

    def redact(
        self,
        text: str,
        *,
        trace_id: str,
        case_id: str | None = None,
        reversible: bool = True,
    ) -> RedactionResult:
        """
        功能说明：按“身份证 -> Luhn银行卡 -> 手机号 -> 邮箱”优先级执行确定性脱敏，
        同文本内相同实体复用同一占位符以保持语义指代一致。

        参数：
            text (str): 待脱敏的原始文本。
            trace_id (str): 全链路追踪 ID。
            case_id (str | None): 脱敏后的申请单号。
            reversible (bool): 是否在内存中建立带 TTL 的可逆占位映射。

        返回：
            RedactionResult: 仅含脱敏文本、计数摘要与映射引用的结构化结果。
        """
        started = time.perf_counter()
        token_map: dict[str, str] = {}
        value_to_placeholder: dict[tuple[str, str], str] = {}
        entity_counters: dict[str, int] = {}
        entity_order: list[str] = []
        total_replacements = 0

        def _register(entity_type: str, raw_value: str) -> str:
            nonlocal total_replacements
            total_replacements += 1
            dedup_key = (entity_type, raw_value)
            existing = value_to_placeholder.get(dedup_key)
            if existing is not None:
                return existing

            idx = entity_counters.get(entity_type, 0) + 1
            entity_counters[entity_type] = idx
            if entity_type not in entity_order:
                entity_order.append(entity_type)
            placeholder = f"[PII_{entity_type.upper()}_{idx}]"
            token_map[placeholder] = raw_value
            value_to_placeholder[dedup_key] = placeholder
            return placeholder

        def _replace_id(match: re.Match[str]) -> str:
            return _register("cn_id_card", match.group(1))

        def _replace_bank_card(match: re.Match[str]) -> str:
            raw_token = match.group(1)
            digits_only = re.sub(r"[ -]", "", raw_token)
            if not _passes_luhn(digits_only):
                return raw_token
            return _register("bank_card", raw_token)

        def _replace_mobile(match: re.Match[str]) -> str:
            return _register("cn_mobile", match.group(1))

        def _replace_email(match: re.Match[str]) -> str:
            return _register("email", match.group(0))

        current = _CN_ID_CARD_RE.sub(_replace_id, text)
        current = _BANK_CARD_RE.sub(_replace_bank_card, current)
        current = _CN_MOBILE_RE.sub(_replace_mobile, current)
        current = _EMAIL_RE.sub(_replace_email, current)

        pii_detected = total_replacements > 0
        token_map_ref: str | None = None
        if pii_detected and reversible:
            token_map_ref = f"pii-map-{uuid4().hex[:TOKEN_MAP_REF_HEX_LEN]}"
            now = time.monotonic()
            with self._vault_lock:
                self._evict_expired_and_overflow_locked(now)
                self._session_vault[token_map_ref] = (
                    now + self._vault_ttl_seconds,
                    token_map,
                )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if self._audit_logger is not None:
            self._audit_logger.log(
                trace_id=trace_id,
                case_id=case_id,
                component="pii_redactor",
                action="ALLOW",
                reason_code="PII_REDACTED" if pii_detected else "PII_CLEAN",
                pii_redacted_flag=pii_detected,
                latency_ms=latency_ms,
            )

        return RedactionResult(
            redacted_text=current,
            pii_detected=pii_detected,
            redaction_count=total_replacements,
            entity_types=entity_order,
            token_map_ref=token_map_ref,
        )

    def detokenize(self, text: str, token_map_ref: str) -> str:
        """
        功能说明：仅限受控内部端点按引用 ID 还原会话级明文，过期自动失效。

        参数：
            text (str): 含脱敏占位符的文本。
            token_map_ref (str): 会话内存映射引用 ID。

        返回：
            str: 还原后的文本。

        异常：
            KeyError: 映射不存在、已被主动销毁或超过 TTL 过期时抛出。
        """
        now = time.monotonic()
        with self._vault_lock:
            entry = self._session_vault.get(token_map_ref)
            if entry is None or entry[0] <= now:
                self._session_vault.pop(token_map_ref, None)
                msg = f"Unknown or expired token_map_ref: {token_map_ref}"
                raise KeyError(msg)
            self._session_vault.move_to_end(token_map_ref)
            token_map = dict(entry[1])

        restored = text
        for placeholder, raw_value in token_map.items():
            restored = restored.replace(placeholder, raw_value)
        return restored

    def clear_session(self, token_map_ref: str) -> None:
        """功能说明：会话结束后显式销毁内存明文映射。"""
        with self._vault_lock:
            self._session_vault.pop(token_map_ref, None)
