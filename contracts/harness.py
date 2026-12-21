"""Harness 安全护栏、审计事件、MCP 运行态 Envelope 及工具副作用策略契约。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class GuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["ALLOW", "DENY", "HOLD_FOR_HITL"]
    guard_name: str
    reason_code: str
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolEnvelopeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    approved_schema_hash: str
    observed_schema_hash: str
    has_side_effect: bool
    allow_auto_retry: bool


class AuditEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    trace_id: str
    case_id: str | None = None
    component: str
    action: Literal["ALLOW", "DENY", "HOLD_FOR_HTTL"]
    reason_code: str
    pii_redacted_flag: bool = False
    redline_triggered: bool = False
    tool_envelope: ToolEnvelopeRecord | None = None
    latency_ms: float | None = None
