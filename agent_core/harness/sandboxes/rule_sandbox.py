"""Python/DSL 风控规则静态 AST 白名单校验与零 eval 受限执行沙盒。"""

from __future__ import annotations

import ast
import math
import time
from collections.abc import Mapping
from pathlib import Path

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import (
    RuleAstSandboxLimits,
    RuntimeLimitsConfig,
)
from contracts.credit_features import VALID_FEATURES_SET
from contracts.harness import GuardAction
from contracts.rules import RuleASTResult, RuleCheckRequest, TranslatedPolicyRule

MAX_AST_DEPTH = 32
ALLOWED_RULE_OPERATORS: frozenset[str] = frozenset({">", ">=", "<", "<=", "==", "!="})

_ALLOWED_BOOL_OPS: tuple[type[ast.boolop], ...] = (ast.And, ast.Or)
_ALLOWED_UNARY_NUMERIC_OPS: tuple[type[ast.unaryop], ...] = (ast.UAdd, ast.USub)
_ALLOWED_BIN_OPS: tuple[type[ast.operator], ...] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
)
_ALLOWED_COMPARE_OPS: tuple[type[ast.cmpop], ...] = (
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)


class RuleSandboxError(ValueError):
    """功能说明：风控规则静态校验不通过或受限 AST 求值期间发生安全/数值异常。"""


def _to_finite_float(raw_value: object) -> float | None:
    """
    功能说明：安全将整数字面量或浮点值转为有限 float。
    捕获超大整数转换触发的 OverflowError（如 400 位整数字面量），防止沙盒崩溃。

    参数：
        raw_value (object): 待转换的数值对象（显式排除 bool）。

    返回：
        float | None: 合法有限浮点数；类型非法、溢出或 NaN/Inf 时返回 None。
    """
    if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
        return None
    try:
        converted = float(raw_value)
    except OverflowError:
        return None
    if not math.isfinite(converted):
        return None
    return converted


def compile_policy_rule(policy_rule: TranslatedPolicyRule) -> str:
    """
    功能说明：将结构化 TranslatedPolicyRule 编译为确定性的标准 Python 布尔表达式，
    供静态 AST 校验与沙盒求值复用。

    参数：
        policy_rule (TranslatedPolicyRule): 结构化风控规则翻译对象。

    返回：
        str: 标准 Python 布尔表达式字符串。

    异常：
        RuleSandboxError: 特征名、运算符或数值阈值不合法时抛出。
    """
    joiner = " and " if policy_rule.logic == "AND" else " or "
    clauses: list[str] = []
    for atom in policy_rule.rules:
        if atom.feature_name not in VALID_FEATURES_SET:
            msg = f"Feature '{atom.feature_name}' is not in VALID_FEATURES_SET."
            raise RuleSandboxError(msg)
        if atom.operator not in ALLOWED_RULE_OPERATORS:
            msg = f"Operator '{atom.operator}' is not allowed."
            raise RuleSandboxError(msg)
        finite_threshold = _to_finite_float(atom.threshold)
        if finite_threshold is None:
            msg = f"Threshold for '{atom.feature_name}' must be a finite number."
            raise RuleSandboxError(msg)
        clauses.append(f"({atom.feature_name} {atom.operator} {finite_threshold!r})")
    return joiner.join(clauses)


def _compute_ast_depth(node: ast.AST, current_depth: int = 1) -> int:
    """功能说明：递归计算语法树最大嵌套深度，防止极端嵌套结构。"""
    children = list(ast.iter_child_nodes(node))
    if not children:
        return current_depth
    return max(_compute_ast_depth(child, current_depth + 1) for child in children)


def _validate_numeric_ast(
    node: ast.expr,
    *,
    allowed_features: frozenset[str],
    referenced: set[str],
    violations: list[str],
) -> None:
    """功能说明：递归校验数值子表达式 AST 白名单与有限常量（无短路收集违规）。"""
    if isinstance(node, ast.Constant):
        raw_val = node.value
        if isinstance(raw_val, bool) or not isinstance(raw_val, int | float):
            violations.append(
                "Only finite numeric constants (int/float) are allowed; "
                f"got {type(raw_val).__name__}."
            )
        elif _to_finite_float(raw_val) is None:
            violations.append(
                "Numeric constant overflows finite float range or is NaN/Inf."
            )
        return

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            violations.append(
                f"Variable '{node.id}' must only be loaded, never assigned."
            )
        elif node.id.startswith("_"):
            violations.append(f"Private/dunder identifier '{node.id}' is forbidden.")
        elif node.id not in allowed_features:
            violations.append(
                f"Unknown feature '{node.id}' is not in allowed feature list."
            )
        else:
            referenced.add(node.id)
        return

    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _ALLOWED_UNARY_NUMERIC_OPS:
            violations.append(
                f"Forbidden unary numeric operator: {type(node.op).__name__}."
            )
        _validate_numeric_ast(
            node.operand,
            allowed_features=allowed_features,
            referenced=referenced,
            violations=violations,
        )
        return

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BIN_OPS:
            violations.append(
                f"Forbidden binary operator: {type(node.op).__name__}."
            )
        _validate_numeric_ast(
            node.left,
            allowed_features=allowed_features,
            referenced=referenced,
            violations=violations,
        )
        _validate_numeric_ast(
            node.right,
            allowed_features=allowed_features,
            referenced=referenced,
            violations=violations,
        )
        return

    violations.append(
        f"Forbidden AST node in numeric expression: {type(node).__name__}."
    )


def _validate_bool_ast(
    node: ast.expr,
    *,
    allowed_features: frozenset[str],
    referenced: set[str],
    violations: list[str],
) -> None:
    """功能说明：递归校验布尔风控谓词 AST 白名单，强制区分布尔谓词与数值表达式。"""
    if isinstance(node, ast.BoolOp):
        if type(node.op) not in _ALLOWED_BOOL_OPS:
            violations.append(
                f"Forbidden boolean operator: {type(node.op).__name__}."
            )
        for child in node.values:
            _validate_bool_ast(
                child,
                allowed_features=allowed_features,
                referenced=referenced,
                violations=violations,
            )
        return

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _validate_bool_ast(
            node.operand,
            allowed_features=allowed_features,
            referenced=referenced,
            violations=violations,
        )
        return

    if isinstance(node, ast.Compare):
        _validate_numeric_ast(
            node.left,
            allowed_features=allowed_features,
            referenced=referenced,
            violations=violations,
        )
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            if type(op) not in _ALLOWED_COMPARE_OPS:
                violations.append(
                    f"Forbidden comparison operator: {type(op).__name__}."
                )
            _validate_numeric_ast(
                comparator,
                allowed_features=allowed_features,
                referenced=referenced,
                violations=violations,
            )
        return

    violations.append(
        f"Forbidden AST node in boolean predicate: {type(node).__name__}."
    )


def _compare_pair(op: ast.cmpop, left: float, right: float) -> bool:
    """功能说明：执行单个白名单比较运算符的确定性比较。"""
    if isinstance(op, ast.Gt):
        return left > right
    if isinstance(op, ast.GtE):
        return left >= right
    if isinstance(op, ast.Lt):
        return left < right
    if isinstance(op, ast.LtE):
        return left <= right
    if isinstance(op, ast.Eq):
        return left == right
    if isinstance(op, ast.NotEq):
        return left != right
    msg = f"Unsupported comparison operator: {type(op).__name__}"
    raise RuleSandboxError(msg)


def _eval_numeric_node(
    node: ast.expr,
    env: Mapping[str, float],
    deadline: float,
) -> float:
    """功能说明：在零 eval 环境下安全求值算术子表达式，检查超时、溢出与除零。"""
    if time.perf_counter() > deadline:
        raise RuleSandboxError("Rule AST evaluation timed out.")

    if isinstance(node, ast.Constant):
        val = _to_finite_float(node.value)
        if val is None:
            msg = (
                "Forbidden or non-finite numeric constant in numeric context: "
                f"{type(node.value).__name__}"
            )
            raise RuleSandboxError(msg)
        return val

    if isinstance(node, ast.Name):
        if node.id not in env:
            msg = f"Missing required feature '{node.id}' in sample_features."
            raise RuleSandboxError(msg)
        val = _to_finite_float(env[node.id])
        if val is None:
            msg = f"Feature '{node.id}' contains non-finite value."
            raise RuleSandboxError(msg)
        return val

    if isinstance(node, ast.UnaryOp):
        operand = _eval_numeric_node(node.operand, env, deadline)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        msg = f"Unsupported unary numeric operator: {type(node.op).__name__}"
        raise RuleSandboxError(msg)

    if isinstance(node, ast.BinOp):
        left = _eval_numeric_node(node.left, env, deadline)
        right = _eval_numeric_node(node.right, env, deadline)
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0.0:
                raise RuleSandboxError("Division by zero in rule expression.")
            res = left / right
        else:
            msg = f"Unsupported binary operator: {type(node.op).__name__}"
            raise RuleSandboxError(msg)
        if not math.isfinite(res):
            raise RuleSandboxError("Arithmetic overflow produced non-finite value.")
        return res

    msg = f"Unsupported numeric AST node: {type(node).__name__}"
    raise RuleSandboxError(msg)


def _eval_bool_node(
    node: ast.expr,
    env: Mapping[str, float],
    deadline: float,
) -> bool:
    """功能说明：在零 eval 环境下递归求值布尔风控规则节点（支持短路与链式比较）。"""
    if time.perf_counter() > deadline:
        raise RuleSandboxError("Rule AST evaluation timed out.")

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for child in node.values:
                if not _eval_bool_node(child, env, deadline):
                    return False
            return True
        if isinstance(node.op, ast.Or):
            for child in node.values:
                if _eval_bool_node(child, env, deadline):
                    return True
            return False
        msg = f"Unsupported boolean operator: {type(node.op).__name__}"
        raise RuleSandboxError(msg)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_bool_node(node.operand, env, deadline)

    if isinstance(node, ast.Compare):
        left_val = _eval_numeric_node(node.left, env, deadline)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right_val = _eval_numeric_node(comparator, env, deadline)
            if not _compare_pair(op, left_val, right_val):
                return False
            left_val = right_val
        return True

    msg = f"Expected boolean predicate node, got: {type(node).__name__}"
    raise RuleSandboxError(msg)


class RuleSandbox:
    """
    功能说明：风控规则静态 AST 白名单校验与零 eval 受限执行沙盒。
    阻断函数调用、属性访问、导入、幂运算炸弹、超大整数溢出、未声明特征与除零异常，
    为 W5-W6 规则翻译自愈 Loop 提供确定性违规反馈与审计落盘。
    """

    def __init__(
        self,
        limits: RuleAstSandboxLimits,
        *,
        allowed_features: frozenset[str] = VALID_FEATURES_SET,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        """
        功能说明：初始化风控规则 AST 沙盒。

        参数：
            limits (RuleAstSandboxLimits): 代码长度、AST 节点数与执行超时上限配置。
            allowed_features (frozenset[str]): 允许引用的风控特征白名单。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。
        """
        self._limits = limits
        self._allowed_features = allowed_features
        self._audit_logger = audit_logger

    @classmethod
    def from_runtime_limits_yaml(
        cls,
        path: str | Path,
        *,
        allowed_features: frozenset[str] = VALID_FEATURES_SET,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> RuleSandbox:
        """
        功能说明：从 configs/runtime_limits.yaml 直接构造规则沙盒实例。

        参数：
            path (str | Path): runtime_limits.yaml 文件路径。
            allowed_features (frozenset[str]): 允许引用的风控特征白名单。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。

        返回：
            RuleSandbox: 规则沙盒实例。
        """
        runtime_cfg = RuntimeLimitsConfig.from_yaml(path)
        return cls(
            limits=runtime_cfg.sandboxes.rule_ast,
            allowed_features=allowed_features,
            audit_logger=audit_logger,
        )

    def _parse_within_limits(
        self,
        expression: str,
    ) -> tuple[ast.Expression | None, RuleASTResult | None, str | None]:
        """功能说明：执行长度、语法、AST 节点总数与嵌套深度前置门禁检查。"""
        stripped = expression.strip()
        if not stripped:
            return (
                None,
                RuleASTResult(
                    is_safe=False,
                    violations=["Rule expression must not be empty or blank."],
                ),
                "RULE_EMPTY_EXPRESSION",
            )

        if len(expression) > self._limits.max_code_length_chars:
            return (
                None,
                RuleASTResult(
                    is_safe=False,
                    violations=[
                        f"Rule expression length {len(expression)} exceeds "
                        f"max_code_length_chars={self._limits.max_code_length_chars}."
                    ],
                ),
                "RULE_LENGTH_LIMIT_EXCEEDED",
            )

        try:
            tree = ast.parse(stripped, mode="eval")
        except SyntaxError as exc:
            return (
                None,
                RuleASTResult(
                    is_safe=False,
                    violations=[f"Invalid Python expression syntax: {exc.msg}."],
                ),
                "RULE_SYNTAX_ERROR",
            )

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > self._limits.max_ast_nodes:
            return (
                None,
                RuleASTResult(
                    is_safe=False,
                    violations=[
                        f"AST node count {node_count} exceeds "
                        f"max_ast_nodes={self._limits.max_ast_nodes}."
                    ],
                ),
                "RULE_AST_NODE_LIMIT_EXCEEDED",
            )

        depth = _compute_ast_depth(tree)
        if depth > MAX_AST_DEPTH:
            return (
                None,
                RuleASTResult(
                    is_safe=False,
                    violations=[
                        f"AST nesting depth {depth} exceeds limit {MAX_AST_DEPTH}."
                    ],
                ),
                "RULE_AST_DEPTH_EXCEEDED",
            )

        return tree, None, None

    def _inspect_ast(
        self,
        expression: str,
    ) -> tuple[ast.Expression | None, RuleASTResult, str]:
        """功能说明：执行完整静态 AST 白名单检查，无短路收集全部违规原因。"""
        tree, fail_result, fail_code = self._parse_within_limits(expression)
        if tree is None or fail_result is not None or fail_code is not None:
            return (
                None,
                fail_result or RuleASTResult(is_safe=False),
                fail_code or "RULE_AST_VIOLATION",
            )

        violations: list[str] = []
        referenced: set[str] = set()
        _validate_bool_ast(
            tree.body,
            allowed_features=self._allowed_features,
            referenced=referenced,
            violations=violations,
        )

        sorted_features = sorted(referenced)
        if not violations and not sorted_features:
            violations.append(
                "Rule expression must reference at least one valid credit feature."
            )

        if violations:
            return (
                None,
                RuleASTResult(
                    is_safe=False,
                    compiled_expression=None,
                    referenced_features=sorted_features,
                    violations=violations,
                ),
                "RULE_AST_VIOLATION",
            )

        return (
            tree,
            RuleASTResult(
                is_safe=True,
                compiled_expression=ast.unparse(tree),
                referenced_features=sorted_features,
                violations=[],
            ),
            "RULE_AST_SAFE",
        )

    def _build_numeric_env(
        self,
        referenced_features: list[str],
        features: Mapping[str, float | int],
    ) -> tuple[dict[str, float] | None, str | None, str | None]:
        """功能说明：校验求值样本特征完整性与有限数值性，返回 (env, code, msg)。"""
        numeric_env: dict[str, float] = {}
        for feat in referenced_features:
            if feat not in features:
                return (
                    None,
                    "RULE_EVAL_MISSING_FEATURE",
                    f"Missing required feature '{feat}' for rule evaluation.",
                )
            raw_val = features[feat]
            if isinstance(raw_val, bool) or not isinstance(raw_val, int | float):
                return (
                    None,
                    "RULE_EVAL_INVALID_VALUE",
                    f"Feature '{feat}' must be numeric, got {type(raw_val).__name__}.",
                )
            fval = _to_finite_float(raw_val)
            if fval is None:
                return (
                    None,
                    "RULE_EVAL_INVALID_VALUE",
                    f"Feature '{feat}' contains non-finite value.",
                )
            numeric_env[feat] = fval
        return numeric_env, None, None

    def _resolve_request_expression(
        self,
        request: RuleCheckRequest,
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """
        功能说明：解析 RuleCheckRequest 中的目标表达式与可选结构化规则编译结果。
        返回 (target_expr, compiled_policy_expr, error_code, error_message)。
        """
        compiled_policy: str | None = None
        if request.policy_rule is not None:
            try:
                compiled_policy = compile_policy_rule(request.policy_rule)
            except RuleSandboxError as exc:
                return None, None, "RULE_AST_VIOLATION", str(exc)

        if request.expression is None:
            if compiled_policy is None:
                return (
                    None,
                    None,
                    "RULE_EMPTY_EXPRESSION",
                    "Either expression or policy_rule must be provided.",
                )
            return compiled_policy, None, None, None

        return request.expression, compiled_policy, None, None

    def _dry_run_sample_features(
        self,
        tree: ast.Expression,
        result: RuleASTResult,
        sample_features: Mapping[str, float | int],
    ) -> tuple[RuleASTResult | None, str | None]:
        """功能说明：使用 sample_features 对通过静态校验的 AST 执行一次零 eval 试跑。"""
        numeric_env, err_code, err_msg = self._build_numeric_env(
            result.referenced_features,
            sample_features,
        )
        if numeric_env is None or err_code is not None:
            return (
                RuleASTResult(
                    is_safe=False,
                    compiled_expression=None,
                    referenced_features=result.referenced_features,
                    violations=[f"Dry-run failed: {err_msg}"],
                ),
                err_code or "RULE_EVAL_INVALID_VALUE",
            )

        deadline = time.perf_counter() + self._limits.execution_timeout_seconds
        try:
            _eval_bool_node(tree.body, numeric_env, deadline)
        except RuleSandboxError as exc:
            return (
                RuleASTResult(
                    is_safe=False,
                    compiled_expression=None,
                    referenced_features=result.referenced_features,
                    violations=[f"Dry-run failed: {exc}"],
                ),
                "RULE_EVAL_RUNTIME_ERROR",
            )
        return None, None

    def validate_expression(
        self,
        expression: str,
        *,
        trace_id: str,
        case_id: str | None = None,
    ) -> RuleASTResult:
        """
        功能说明：校验单条 Python/DSL 风控规则表达式并记录结构化审计事件。

        参数：
            expression (str): 待校验的规则表达式字符串。
            trace_id (str): 全链路追踪 ID。
            case_id (str | None): 脱敏后的申请单号。

        返回：
            RuleASTResult: 静态校验结果、规范化编译表达式与违规列表。
        """
        started = time.perf_counter()
        _, result, reason_code = self._inspect_ast(expression)
        self._emit_audit(
            trace_id=trace_id,
            case_id=case_id,
            action="ALLOW" if result.is_safe else "DENY",
            reason_code=reason_code,
            started=started,
        )
        return result

    def evaluate(
        self,
        expression: str,
        features: Mapping[str, float | int],
        *,
        trace_id: str,
        case_id: str | None = None,
    ) -> bool:
        """
        功能说明：静态校验通过后，在纯 AST 沙盒内求值并返回布尔判定结果。

        参数：
            expression (str): 待求值的风控规则表达式。
            features (Mapping[str, float | int]): 特征名到数值的映射。
            trace_id (str): 全链路追踪 ID。
            case_id (str | None): 脱敏后的申请单号。

        返回：
            bool: 规则是否命中。

        异常：
            RuleSandboxError: 静态校验不通过、缺特征、非有限值、除零或超时时抛出。
        """
        started = time.perf_counter()
        tree, result, reason_code = self._inspect_ast(expression)
        if tree is None or not result.is_safe:
            self._emit_audit(
                trace_id=trace_id,
                case_id=case_id,
                action="DENY",
                reason_code=reason_code,
                started=started,
            )
            joined = "; ".join(result.violations)
            raise RuleSandboxError(f"Unsafe rule expression blocked: {joined}")

        numeric_env, err_code, err_msg = self._build_numeric_env(
            result.referenced_features,
            features,
        )
        if numeric_env is None or err_code is not None:
            self._emit_audit(
                trace_id=trace_id,
                case_id=case_id,
                action="DENY",
                reason_code=err_code or "RULE_EVAL_INVALID_VALUE",
                started=started,
            )
            raise RuleSandboxError(err_msg or "Invalid sample features.")

        deadline = time.perf_counter() + self._limits.execution_timeout_seconds
        try:
            verdict = _eval_bool_node(tree.body, numeric_env, deadline)
        except RuleSandboxError:
            self._emit_audit(
                trace_id=trace_id,
                case_id=case_id,
                action="DENY",
                reason_code="RULE_EVAL_RUNTIME_ERROR",
                started=started,
            )
            raise

        self._emit_audit(
            trace_id=trace_id,
            case_id=case_id,
            action="ALLOW",
            reason_code="RULE_EVAL_EXECUTED",
            started=started,
        )
        return verdict

    def check_request(
        self,
        request: RuleCheckRequest,
        *,
        case_id: str | None = None,
    ) -> RuleASTResult:
        """
        功能说明：消费 contracts/rules.py RuleCheckRequest，支持结构化规则编译、
        双输入一致性核验、静态白名单检查与可选 sample_features 沙盒试跑验证。

        参数：
            request (RuleCheckRequest): 强类型规则校验请求。
            case_id (str | None): 脱敏后的申请单号。

        返回：
            RuleASTResult: 校验与试跑后的最终结果对象。
        """
        started = time.perf_counter()
        target_expr, compiled_policy, err_code, err_msg = (
            self._resolve_request_expression(request)
        )
        if target_expr is None or err_code is not None:
            res = RuleASTResult(
                is_safe=False,
                violations=[err_msg or "Invalid rule check request."],
            )
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=case_id,
                action="DENY",
                reason_code=err_code or "RULE_AST_VIOLATION",
                started=started,
            )
            return res

        tree, result, reason_code = self._inspect_ast(target_expr)
        if not result.is_safe or tree is None:
            self._emit_audit(
                trace_id=request.trace_id,
                case_id=case_id,
                action="DENY",
                reason_code=reason_code,
                started=started,
            )
            return result

        # 若同时提供 expression 与 policy_rule，强制核验两者规范化 AST 一致，防语义分叉
        if compiled_policy is not None:
            _, policy_result, policy_code = self._inspect_ast(compiled_policy)
            if not policy_result.is_safe:
                self._emit_audit(
                    trace_id=request.trace_id,
                    case_id=case_id,
                    action="DENY",
                    reason_code=policy_code,
                    started=started,
                )
                return policy_result
            if result.compiled_expression != policy_result.compiled_expression:
                mismatch = RuleASTResult(
                    is_safe=False,
                    compiled_expression=None,
                    referenced_features=result.referenced_features,
                    violations=[
                        "Provided expression does not match compiled policy_rule."
                    ],
                )
                self._emit_audit(
                    trace_id=request.trace_id,
                    case_id=case_id,
                    action="DENY",
                    reason_code="RULE_POLICY_EXPRESSION_MISMATCH",
                    started=started,
                )
                return mismatch

        if request.sample_features is not None:
            dry_fail, dry_code = self._dry_run_sample_features(
                tree,
                result,
                request.sample_features,
            )
            if dry_fail is not None:
                self._emit_audit(
                    trace_id=request.trace_id,
                    case_id=case_id,
                    action="DENY",
                    reason_code=dry_code or "RULE_EVAL_RUNTIME_ERROR",
                    started=started,
                )
                return dry_fail

        self._emit_audit(
            trace_id=request.trace_id,
            case_id=case_id,
            action="ALLOW",
            reason_code="RULE_AST_SAFE",
            started=started,
        )
        return result

    def _emit_audit(
        self,
        *,
        trace_id: str,
        case_id: str | None,
        action: GuardAction,
        reason_code: str,
        started: float,
    ) -> None:
        """功能说明：向结构化审计记录器写入规则沙盒校验/求值事件。"""
        if self._audit_logger is None:
            return
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self._audit_logger.log(
            trace_id=trace_id,
            case_id=case_id,
            component="rule_sandbox",
            action=action,
            reason_code=reason_code,
            latency_ms=latency_ms,
        )
