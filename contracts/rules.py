"""风控规则校验、规则 AST 沙盒与只读 SQL 沙盒结果契约（W1 锁定契约，W5 接 Loop）。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.credit_features import VALID_FEATURES_SET


class RuleAtom(BaseModel):
    """
    功能说明：单条风控规则原子（强绑定 16 特征白名单，杜绝模型编造字段）。
    """

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    operator: Literal[">", ">=", "<", "<=", "==", "!="]
    threshold: float = Field(..., allow_inf_nan=False)

    @field_validator("feature_name")
    @classmethod
    def _must_be_valid_feature(cls, value: str) -> str:
        """
        功能说明：校验规则引用的特征名必须存在于全系统 16 维白名单中。

        参数：
            value (str): 待校验的特征名。

        返回：
            str: 合法的标准特征名。

        异常：
            ValueError: 字段名不在 VALID_FEATURES_SET 中时抛出。
        """
        if value not in VALID_FEATURES_SET:
            raise ValueError(
                f"非法风控特征字段 '{value}', 必须属于 VALID_FEATURES 16 特征白名单"
            )
        return value


class TranslatedPolicyRule(BaseModel):
    """
    功能说明：对齐原 RiskRuleTranslate v3.0 的强类型规则翻译结构化输出契约。
    """

    model_config = ConfigDict(extra="forbid")

    thinking_process: str = Field(..., min_length=1)
    policy_title: str = Field(..., min_length=1, max_length=128)
    action: Literal["Reject", "Approve", "ManualReview"]
    logic: Literal["AND", "OR"] = "AND"
    rules: list[RuleAtom] = Field(..., min_length=1)


class RuleCheckRequest(BaseModel):
    """
    功能说明：传给 Python/DSL 规则 AST 沙盒的统一校验请求契约。
    支持直接校验候选表达式字符串，或校验结构化 TranslatedPolicyRule。
    """

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(..., min_length=8, max_length=64)
    expression: str | None = Field(
        default=None,
        min_length=1,
        max_length=4000,
        description="待静态 AST 校验的候选风控规则表达式",
    )
    policy_rule: TranslatedPolicyRule | None = Field(
        default=None,
        description="待编译并校验的结构化规则翻译对象",
    )
    sample_features: dict[str, float] | None = Field(
        default=None,
        description="可选的沙盒试运行特征样本（仅允许标准白名单字段）",
    )

    @model_validator(mode="after")
    def _validate_request_payload(self) -> RuleCheckRequest:
        """
        功能说明：确保请求至少携带表达式或结构化规则之一，并校验样本特征名合法。

        返回：
            RuleCheckRequest: 校验通过的规则校验请求对象。

        异常：
            ValueError: 缺少校验目标或样本含未授权字段时抛出。
        """
        if self.expression is None and self.policy_rule is None:
            raise ValueError("expression 与 policy_rule 至少需提供一项")
        if self.sample_features is not None:
            unknown = set(self.sample_features.keys()) - VALID_FEATURES_SET
            if unknown:
                raise ValueError(
                    f"sample_features 包含未授权特征字段: {sorted(unknown)}"
                )
        return self


class RuleASTResult(BaseModel):
    """
    功能说明：Python/DSL 风控规则静态 AST 校验与编译结果契约。
    """

    model_config = ConfigDict(extra="forbid")

    is_safe: bool
    compiled_expression: str | None = None
    referenced_features: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class SqlASTResult(BaseModel):
    """
    功能说明：风险数据挖掘只读 SQL 静态 AST（sqlglot）校验结果契约。
    """

    model_config = ConfigDict(extra="forbid")

    is_safe: bool
    is_readonly: bool
    sanitized_sql: str | None = None
    referenced_tables: list[str] = Field(default_factory=list)
    limit_applied: int | None = Field(default=None, ge=1)
    violations: list[str] = Field(default_factory=list)
