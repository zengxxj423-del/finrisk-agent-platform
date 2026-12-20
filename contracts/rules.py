"""风控规则校验与规则 AST 解析结果契约（W1 锁定契约，W5 接入自愈 Loop）。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from contracts.credit_features import VALID_FEATURES_SET


class RuleAtom(BaseModel):
    """风控规则原子 (强绑定 16 特征白名单，杜绝模型编造不存在的字段)"""

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    operator: Literal[">", ">=", "<", "<=", "==", "!="]
    threshold: float

    @field_validator("feature_name")
    @classmethod
    def _must_be_valid_feature(cls, value: str) -> str:
        if value not in VALID_FEATURES_SET:
            raise ValueError(
                f"非法风控特征字段 '{value}', 必须属于 VALID_FEATURES 16 特征白名单"
            )
        return value


class TranslatedPolicyRule(BaseModel):
    """对齐原 RiskRuleTranslate v3.0 的强类型规则翻译输出契约"""

    model_config = ConfigDict(extra="forbid")

    thinking_process: str = Field(..., min_length=1)
    policy_title: str = Field(..., min_length=1, max_length=128)
    action: Literal["Reject", "Approve", "ManualReview"]
    logic: Literal["AND", "OR"] = "AND"
    rules: list[RuleAtom] = Field(..., min_length=1)


class RuleASTResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_safe: bool
    compiled_expression: str | None = None
    violations: list[str] = Field(default_factory=list)
