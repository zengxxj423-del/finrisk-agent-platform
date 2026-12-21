"""Harness 安全护栏、审计事件、MCP 运行态 Envelope 及工具副作用策略契约。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

GuardAction = Literal["ALLOW", "DENY", "HOLD_FOR_HITL"]
SideEffectLevel = Literal["READ_ONLY", "IDEMPOTENT_WRITE", "NON_IDEMPOTENT_WRITE"]


class CallerContext(BaseModel):
    """
    功能说明：前置鉴权与权限范围校验上下文，约束调用方被授权访问的工具白名单。
    """

    model_config = ConfigDict(extra="forbid")

    caller_id: str = Field(..., min_length=1, max_length=64)
    role: Literal["credit_analyst", "risk_officer", "auditor", "service_account"]
    allowed_tools: frozenset[str] = Field(default_factory=frozenset)
    trace_id: str = Field(..., min_length=8, max_length=64)


class RedactionResult(BaseModel):
    """
    功能说明：前置会话级 PII 脱敏器的结构化输出契约。
    仅承载脱敏后的安全文本与统计摘要，严禁在此对象内回传原始明文 PII。
    """

    model_config = ConfigDict(extra="forbid")

    redacted_text: str
    pii_detected: bool
    redaction_count: int = Field(default=0, ge=0)
    entity_types: list[str] = Field(default_factory=list)
    token_map_ref: str | None = Field(
        default=None,
        description="会话内存级可逆映射引用 ID（严禁落入外部日志或评测仓）",
    )


class GuardrailResult(BaseModel):
    """
    功能说明：安全护栏统一裁决结果契约。
    """

    model_config = ConfigDict(extra="forbid")

    action: GuardAction
    guard_name: str
    reason_code: str
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolEnvelopeRecord(BaseModel):
    """
    功能说明：MCP 工具运行态安全信封记录，与 configs/mcp_tool_hashes.lock.json
    严格对齐，在契约层强制执行“具备副作用的工具严禁自动重试”不变量。
    """

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(..., min_length=1, max_length=128)
    tool_version: str = Field(default="0.1.0", min_length=1, max_length=32)
    approved_schema_hash: str = Field(..., min_length=16, max_length=128)
    observed_schema_hash: str = Field(..., min_length=16, max_length=128)
    side_effect_level: SideEffectLevel
    allow_auto_retry: bool
    retry_attempt: int = Field(default=0, ge=0)

    @property
    def has_side_effect(self) -> bool:
        """返回该工具是否具备外部状态写副作用。"""
        return self.side_effect_level != "READ_ONLY"

    @property
    def schema_hash_matched(self) -> bool:
        """返回运行态实测 Schema 哈希是否与预批准锁定哈希一致。"""
        return self.approved_schema_hash == self.observed_schema_hash

    @model_validator(mode="after")
    def _forbid_auto_retry_for_side_effect_tools(self) -> ToolEnvelopeRecord:
        """
        功能说明：契约级硬不变量，任何非 READ_ONLY 工具禁止开启自动重试，
        防止金融写操作在超时/异常下引发重复放款或状态污染。

        返回：
            ToolEnvelopeRecord: 校验通过的工具安全信封记录。

        异常：
            ValueError: 具备副作用的工具配置 allow_auto_retry=True 时抛出。
        """
        if self.side_effect_level != "READ_ONLY" and self.allow_auto_retry:
            raise ValueError(
                f"工具 '{self.tool_name}' 副作用等级为 {self.side_effect_level}，"
                "严禁启用 allow_auto_retry=True"
            )
        return self


class AuditEvent(BaseModel):
    """
    功能说明：全链路结构化审计事件契约，供 audit_logger.py 落盘为 JSONL。
    """

    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    trace_id: str = Field(..., min_length=8, max_length=64)
    case_id: str | None = None
    component: str
    action: GuardAction
    reason_code: str
    pii_redacted_flag: bool = False
    redline_triggered: bool = False
    tool_envelope: ToolEnvelopeRecord | None = None
    latency_ms: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
