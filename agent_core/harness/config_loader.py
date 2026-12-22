"""Harness 配置文件强类型加载器（启动期 Fail-Fast 契约校验）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.harness import SideEffectLevel

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """
    功能说明：安全加载 YAML 配置文件并校验顶层为映射对象，避免空文件返回 None。

    参数：
        path (str | Path): YAML 文件路径。

    返回：
        dict[str, Any]: 解析后的顶层配置字典。

    异常：
        ValueError: YAML 内容为空或顶层非键值对映射时抛出。
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Config file '{path}' must contain a non-empty YAML mapping."
        raise ValueError(msg)
    return raw


class HardRejectRedlinesConfig(BaseModel):
    """功能说明：金融硬拒贷红线配置契约。"""

    model_config = ConfigDict(extra="forbid")

    max_pd_auto_reject: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    max_past_due_90_plus_count: int = Field(ge=1)
    max_debt_ratio_with_income: float = Field(gt=0.0, allow_inf_nan=False)
    min_income_for_dti_redline: float = Field(ge=0.0, allow_inf_nan=False)
    forbid_blacklist_hit: bool = True
    forbid_sanction_or_aml_hit: bool = True


class RiskTiersConfig(BaseModel):
    """功能说明：PD 风险分层与 HITL 门禁阈值配置契约。"""

    model_config = ConfigDict(extra="forbid")

    low_risk_max_pd: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    medium_risk_max_pd: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    high_risk_hitl_min_pd: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)


class RedlinePolicyConfig(BaseModel):
    """功能说明：configs/redlines.yaml 强类型配置，强制校验风险分层区间连续性。"""

    model_config = ConfigDict(extra="forbid")

    policy_version: str = Field(min_length=1)
    calibrated_model_version: str = Field(min_length=1)
    hard_reject_redlines: HardRejectRedlinesConfig
    risk_tiers: RiskTiersConfig

    @model_validator(mode="after")
    def _validate_threshold_continuity(self) -> RedlinePolicyConfig:
        """
        功能说明：校验分层区间连续且无重叠，防止出现未覆盖 PD 死区。

        返回：
            RedlinePolicyConfig: 校验通过的红线策略配置对象。

        异常：
            ValueError: 阈值不满足单调连续约束时抛出。
        """
        low_max = self.risk_tiers.low_risk_max_pd
        med_max = self.risk_tiers.medium_risk_max_pd
        high_min = self.risk_tiers.high_risk_hitl_min_pd
        reject_pd = self.hard_reject_redlines.max_pd_auto_reject

        if not (low_max < med_max == high_min < reject_pd):
            msg = (
                "Risk tier thresholds must satisfy "
                "low_risk_max_pd < medium_risk_max_pd == "
                "high_risk_hitl_min_pd < max_pd_auto_reject"
            )
            raise ValueError(msg)
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> RedlinePolicyConfig:
        """
        功能说明：从 YAML 文件加载并校验红线策略配置。

        参数：
            path (str | Path): redlines.yaml 文件路径。

        返回：
            RedlinePolicyConfig: 校验通过的配置实例。
        """
        return cls.model_validate(_load_yaml_mapping(path))


class ScoringClientLimits(BaseModel):
    """功能说明：资产 B 调用资产 A 的跨服务超时与断路器配置。"""

    model_config = ConfigDict(extra="forbid")

    connect_timeout_seconds: float = Field(gt=0.0, allow_inf_nan=False)
    read_timeout_seconds: float = Field(gt=0.0, allow_inf_nan=False)
    max_retries: int = Field(ge=0, le=3)
    circuit_breaker_failure_threshold: int = Field(ge=1)
    circuit_breaker_recovery_seconds: float = Field(gt=0.0, allow_inf_nan=False)


class RuleAstSandboxLimits(BaseModel):
    """功能说明：Python/DSL 规则静态 AST 沙盒执行上限配置。"""

    model_config = ConfigDict(extra="forbid")

    max_code_length_chars: int = Field(ge=100)
    max_ast_nodes: int = Field(ge=10)
    execution_timeout_seconds: float = Field(gt=0.0, allow_inf_nan=False)


class SqlReadonlySandboxLimits(BaseModel):
    """功能说明：只读 SQL 沙盒长度、LIMIT 强制与超时上限配置。"""

    model_config = ConfigDict(extra="forbid")

    max_query_length_chars: int = Field(ge=100)
    enforce_limit: bool = True
    default_max_rows: int = Field(ge=1)
    query_timeout_seconds: float = Field(gt=0.0, allow_inf_nan=False)


class SandboxesLimits(BaseModel):
    """功能说明：双语言安全沙盒聚合限制配置。"""

    model_config = ConfigDict(extra="forbid")

    rule_ast: RuleAstSandboxLimits
    sql_readonly: SqlReadonlySandboxLimits


class LoopControlsLimits(BaseModel):
    """功能说明：受控自愈 Loop 熔断上限与上下文压缩触发配置。"""

    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(ge=1, le=20)
    max_token_budget: int = Field(ge=500)
    max_consecutive_same_errors: int = Field(ge=1)
    context_compression_token_threshold: int = Field(ge=500)

    @model_validator(mode="after")
    def _validate_loop_invariants(self) -> LoopControlsLimits:
        """
        功能说明：校验压缩阈值早于总 Token 熔断阈值，且连续报错上限不超过总步数。

        返回：
            LoopControlsLimits: 校验通过的 Loop 熔断配置对象。

        异常：
            ValueError: 熔断参数存在逻辑冲突时抛出。
        """
        if self.context_compression_token_threshold >= self.max_token_budget:
            msg = (
                "context_compression_token_threshold must be strictly less than "
                "max_token_budget"
            )
            raise ValueError(msg)
        if self.max_consecutive_same_errors > self.max_steps:
            msg = "max_consecutive_same_errors must be <= max_steps"
            raise ValueError(msg)
        return self


class GraphControlsLimits(BaseModel):
    """功能说明：动态子图递归深度、并发度与单分支超时上限配置。"""

    model_config = ConfigDict(extra="forbid")

    max_subflow_depth: int = Field(ge=1, le=10)
    max_parallel_subflows: int = Field(ge=1, le=16)
    subflow_timeout_seconds: float = Field(gt=0.0, allow_inf_nan=False)


class RuntimeLimitsConfig(BaseModel):
    """功能说明：configs/runtime_limits.yaml 强类型配置。"""

    model_config = ConfigDict(extra="forbid")

    config_version: str = Field(min_length=1)
    scoring_client: ScoringClientLimits
    sandboxes: SandboxesLimits
    loop_controls: LoopControlsLimits
    graph_controls: GraphControlsLimits

    @classmethod
    def from_yaml(cls, path: str | Path) -> RuntimeLimitsConfig:
        """
        功能说明：从 YAML 文件加载并校验运行时熔断限制配置。

        参数：
            path (str | Path): runtime_limits.yaml 文件路径。

        返回：
            RuntimeLimitsConfig: 校验通过的配置实例。
        """
        return cls.model_validate(_load_yaml_mapping(path))


class ToolLockPolicy(BaseModel):
    """功能说明：MCP 工具锁定全局安全策略配置。"""

    model_config = ConfigDict(extra="forbid")

    strict_pinning: bool = True
    block_on_mismatch: bool = True
    forbid_auto_retry_side_effects: list[SideEffectLevel]


class ToolLockEntry(BaseModel):
    """功能说明：单条 MCP 工具锁定记录（供 mcp_envelope_guard 校验）。"""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    side_effect_level: SideEffectLevel
    allow_auto_retry: bool = False
    canonical_schema_sha256: str = Field(min_length=1)
    input_schema_sha256: str | None = None
    description: str = Field(min_length=1)

    @property
    def is_valid_sha256(self) -> bool:
        """功能说明：判断锁定哈希是否为合法 64 位小写 SHA-256（拦截 TBD 占位符）。"""
        return bool(_SHA256_HEX_RE.fullmatch(self.canonical_schema_sha256))


class McpToolLockFile(BaseModel):
    """功能说明：configs/mcp_tool_hashes.lock.json 强类型配置。"""

    model_config = ConfigDict(extra="forbid")

    lock_version: str = Field(min_length=1)
    hash_algorithm: Literal["sha256"] = "sha256"
    policy: ToolLockPolicy
    tools: dict[str, ToolLockEntry]

    @model_validator(mode="after")
    def _validate_retry_side_effect_policy(self) -> McpToolLockFile:
        """
        功能说明：校验处于禁止自动重试副作用级别的工具均关闭 allow_auto_retry。

        返回：
            McpToolLockFile: 校验通过的锁文件配置对象。

        异常：
            ValueError: 写副作用工具错误启用自动重试时抛出。
        """
        forbidden = set(self.policy.forbid_auto_retry_side_effects)
        for name, entry in self.tools.items():
            if entry.side_effect_level in forbidden and entry.allow_auto_retry:
                msg = (
                    f"Tool '{name}' has side_effect_level="
                    f"{entry.side_effect_level} and cannot enable auto retry."
                )
                raise ValueError(msg)
        return self

    @classmethod
    def from_json(cls, path: str | Path) -> McpToolLockFile:
        """
        功能说明：从 JSON 文件加载并校验 MCP 工具哈希锁文件。

        参数：
            path (str | Path): mcp_tool_hashes.lock.json 文件路径。

        返回：
            McpToolLockFile: 校验通过的锁文件实例。
        """
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)
