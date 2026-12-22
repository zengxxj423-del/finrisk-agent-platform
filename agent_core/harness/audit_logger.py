"""结构化 JSONL 审计日志与全链路 Trace_ID 落盘记录器（自动过滤敏感 PII 字段）。"""

from __future__ import annotations

import re
import threading
from collections import deque
from pathlib import Path

from contracts.harness import AuditEvent, GuardAction, ToolEnvelopeRecord

DEFAULT_MAX_MEMORY_EVENTS = 10000 # 内存缓存事件上限，防止长驻服务 OOM

# 审计字段防明文 PII 落盘哨兵正则（身份证 / 手机号 / 邮箱）
_AUDIT_PII_SENTINEL_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
    r"|(?<!\d)1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

class StructuredAuditLogger:
    """
    功能说明：将 AuditEvent 以线程安全方式追加落盘为 JSONL，
    并在写盘前执行明文 PII 防泄露哨兵拦截。
    """

    def __init__(
        self,
        log_path: str | Path | None = None,
        *,
        max_memory_events: int | None = DEFAULT_MAX_MEMORY_EVENTS,
    ) -> None:
        """
        功能说明：初始化结构化审计记录器。

        参数：
            log_path (str | Path | None): JSONL 落盘文件路径，为 None 时仅驻留内存。
            max_memory_events (int | None): 内存保留事件上限，防生产环境 OOM。
        """
        self._log_path = Path(log_path) if log_path is not None else None
        self._events: deque[AuditEvent] = deque(maxlen=max_memory_events)
        self._lock = threading.Lock()
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _assert_no_raw_pii(event: AuditEvent) -> None:
        """
        功能说明：纵深防御哨兵，禁止将原始明文 PII 误填入审计事件业务字段。

        参数：
            event (AuditEvent): 待落盘的审计事件对象。

        异常：
            ValueError: 检测到疑似明文身份证、手机号或邮箱时直接拒写。
        """
        fields_to_check = (event.case_id, event.reason_code, event.component)
        for field_val in fields_to_check:
            if field_val and _AUDIT_PII_SENTINEL_RE.search(field_val):
                msg = (
                    "AuditEvent 检测到疑似未脱敏明文 PII，已强制阻断落盘 "
                    f"(component={event.component}), trace_id={event.trace_id}"
                )
                raise ValueError(msg)

    def record(self, event: AuditEvent) -> AuditEvent:
        """
        功能说明：校验并线程安全地持久化一条 AuditEvent。

        参数：
            event (AuditEvent): 已通过契约校验的审计事件。

        返回：
            AuditEvent: 成功记录的审计事件实例。

        异常：
            ValueError: 触发明文 PII 防泄露哨兵时抛出。
        """
        self._assert_no_raw_pii(event)
        with self._lock:
            self._events.append(event)
            if self._log_path is not None:
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(event.model_dump_json() + "\n")
        return event

    def log(
        self,
        *,
        trace_id: str,
        component: str,
        action: GuardAction,
        reason_code: str,
        case_id: str | None = None,
        pii_redacted_flag: bool = False,
        redline_triggered: bool = False,
        tool_envelope: ToolEnvelopeRecord | None = None,
        latency_ms: float | None = None,
    ) -> AuditEvent:
        """
        功能说明：构造并持久化结构化审计事件。

        参数：
            trace_id (str): 全链路追踪 ID。
            component (str): 触发审计的组件名。
            action (GuardAction): 护栏裁决动作（ALLOW/DENY/HOLD_FOR_HITL）。
            reason_code (str): 结构化原因码。
            case_id (str | None): 脱敏后的申请单号。
            pii_redacted_flag (bool): 是否发生过 PII 脱敏。
            redline_triggered (bool): 是否触发金融拒贷红线。
            tool_envelope (ToolEnvelopeRecord | None): MCP 工具安全信封记录。
            latency_ms (float | None): 执行耗时（毫秒）。

        返回：
            AuditEvent: 已持久化的审计事件。
        """
        event = AuditEvent(
            trace_id=trace_id,
            case_id=case_id,
            component=component,
            action=action,
            reason_code=reason_code,
            pii_redacted_flag=pii_redacted_flag,
            redline_triggered=redline_triggered,
            tool_envelope=tool_envelope,
            latency_ms=latency_ms,
        )
        return self.record(event)

    @property
    def events(self) -> list[AuditEvent]:
        """功能说明：线程安全地返回当前内存审计事件快照列表。"""
        with self._lock:
            return list(self._events)

    def get_events_by_trace(self, trace_id: str) -> list[AuditEvent]:
        """
        功能说明：按 trace_id 检索内存中的全链路审计事件。

        参数：
            trace_id (str): 全链路追踪 ID。

        返回：
            list[AuditEvent]: 匹配的审计事件列表。
        """
        with self._lock:
            return [ev for ev in self._events if ev.trace_id == trace_id]

