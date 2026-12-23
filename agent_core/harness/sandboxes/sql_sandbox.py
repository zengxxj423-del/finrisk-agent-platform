"""只读 SQL 静态 AST（sqlglot）安全校验沙盒与强制 LIMIT 改写器。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, SqlglotError

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import (
    RuntimeLimitsConfig,
    SqlReadonlySandboxLimits,
)
from contracts.harness import GuardAction
from contracts.rules import SqlASTResult

DEFAULT_SQL_DIALECT = "postgres"

FORBIDDEN_SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {
        "pg_catalog",
        "information_schema",
        "mysql",
        "performance_schema",
        "sys",
    }
)

FORBIDDEN_SYSTEM_TABLES: frozenset[str] = frozenset(
    {
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "pg_shadow",
        "pg_authid",
        "pg_roles",
        "pg_user",
        "pg_stat_activity",
    }
)

FORBIDDEN_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_sleep",
        "sleep",
        "benchmark",
        "waitfor",
        "dbms_lock",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "load_file",
        "load_extension",
        "sqlite_compileoption_get",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "set_config",
        "current_setting",
        "xp_cmdshell",
        "sys_exec",
        "sys_eval",
    }
)

_WRITE_SIDE_EFFECT_FUNCTIONS: frozenset[str] = frozenset(
    {
        "dblink_exec",
        "lo_import",
        "lo_export",
        "load_extension",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "set_config",
        "xp_cmdshell",
        "sys_exec",
        "sys_eval",
    }
)

_FORBIDDEN_AST_NODE_NAMES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Merge",
    "Command",
    "Grant",
    "Revoke",
    "TruncateTable",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Pragma",
    "Copy",
    "LoadData",
    "Into",
    "Lock",
    "Attach",
    "Detach",
    "Execute",
    "Call",
    "Use",
    "Kill",
    "Replace",
    "Export",
)


def _resolve_expression_types(names: tuple[str, ...]) -> tuple[type[Any], ...]:
    """功能说明：按名称解析当前 sqlglot 版本存在的 AST 节点类型，保证跨版本兼容。"""
    resolved: list[type[Any]] = []
    for name in names:
        candidate = getattr(exp, name, None)
        if isinstance(candidate, type):
            resolved.append(candidate)
    return tuple(resolved)


_ALLOWED_ROOT_TYPES: tuple[type[Any], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)
_FORBIDDEN_AST_NODE_TYPES: tuple[type[Any], ...] = _resolve_expression_types(
    _FORBIDDEN_AST_NODE_NAMES,
)


@dataclass
class _AstSecurityFindings:
    """功能说明：内部结构化安全扫描汇总对象，用于在各校验阶段间传递状态。"""

    is_readonly: bool = True
    has_recursive_cte: bool = False
    has_forbidden_func: bool = False
    has_system_table: bool = False
    has_disallowed_table: bool = False
    has_invalid_limit: bool = False
    violations: list[str] | None = None

    def __post_init__(self) -> None:
        if self.violations is None:
            self.violations = []


def _extract_function_name(node: Any) -> str | None:
    """功能说明：提取 AST 函数节点的小写名称，优先兼容未内置函数（exp.Anonymous）。"""
    if isinstance(node, exp.Anonymous):
        raw_name = str(node.name).strip().lower()
        return raw_name or None
    if isinstance(node, exp.Func):
        sql_name = str(node.sql_name()).strip().lower()
        if sql_name:
            return sql_name
        fallback = str(node.name).strip().lower()
        return fallback or None
    return None


def _extract_positive_limit(limit_node: Any) -> tuple[int | None, bool]:
    """
    功能说明：解析 LIMIT / FETCH 节点的整数行数。

    参数：
        limit_node (Any): sqlglot 的 exp.Limit 或 exp.Fetch 节点。

    返回：
        tuple[int | None, bool]: (limit_value, is_invalid_non_positive)。
            - 正整数返回 (n, False)
            - <= 0 或负数返回 (None, True)
            - 非整数字面量（如 LIMIT ALL）返回 (None, False) 供上层强制截断
    """
    count_expr: Any = None
    if isinstance(limit_node, exp.Limit):
        count_expr = limit_node.expression
    elif isinstance(limit_node, exp.Fetch):
        count_expr = limit_node.args.get("count")

    if isinstance(count_expr, exp.Neg):
        return None, True
    if isinstance(count_expr, exp.Literal) and count_expr.is_int:
        parsed_val = int(str(count_expr.this))
        if parsed_val <= 0:
            return None, True
        return parsed_val, False
    return None, False


def _collect_physical_tables_scoped(
    node: Any,
    visible_ctes: frozenset[str],
    physical_tables: set[str],
    shadowed_system_ctes: set[str],
) -> None:
    """
    功能说明：按严格 SQL 词法作用域递归提取真实物理表引用，
    彻底封堵非递归自引用 CTE 与子查询局部 CTE 遮蔽外层物理表的白名单绕过漏洞。

    参数：
        node (Any): 当前遍历的 sqlglot AST 节点。
        visible_ctes (frozenset[str]): 当前词法作用域内已生效的前置 CTE 别名集合。
        physical_tables (set[str]): 收集到的物理表规范名输出集合。
        shadowed_system_ctes (set[str]): 收集到的试图与系统表同名的 CTE 别名集合。
    """
    if not isinstance(node, exp.Expression):
        return

    if isinstance(node, exp.Table):
        catalog = str(node.catalog or "").strip().lower()
        db = str(node.db or "").strip().lower()
        name = str(node.name or "").strip().lower()
        if not name:
            return
        if not catalog and not db and name in visible_ctes:
            return
        full_name = ".".join(part for part in (catalog, db, name) if part)
        physical_tables.add(full_name)
        return

    with_node = node.args.get("with")
    next_visible = set(visible_ctes)
    if isinstance(with_node, exp.With):
        # 逐条处理 CTE：主体仅可见其之前声明的 CTE，不可自引用遮蔽真实物理表
        for cte in with_node.expressions:
            if not isinstance(cte, exp.CTE):
                continue
            _collect_physical_tables_scoped(
                cte.this,
                frozenset(next_visible),
                physical_tables,
                shadowed_system_ctes,
            )
            alias = str(cte.alias_or_name).strip().lower()
            if alias:
                if alias in FORBIDDEN_SYSTEM_TABLES:
                    shadowed_system_ctes.add(alias)
                next_visible.add(alias)

    child_scope = frozenset(next_visible)
    for arg_key, arg_val in node.args.items():
        if arg_key == "with":
            continue
        if isinstance(arg_val, exp.Expression):
            _collect_physical_tables_scoped(
                arg_val,
                child_scope,
                physical_tables,
                shadowed_system_ctes,
            )
        elif isinstance(arg_val, list):
            for item in arg_val:
                _collect_physical_tables_scoped(
                    item,
                    child_scope,
                    physical_tables,
                    shadowed_system_ctes,
                )


class SqlSandbox:
    """
    功能说明：面向金融风险数据挖掘的只读 SQL 静态 AST 校验沙盒。
    阻断多语句堆叠、DDL/DML、可写 CTE、递归 CTE DoS、SELECT INTO、行锁、
    危险函数、CTE 遮蔽绕过与系统表访问，强制注入或截断 LIMIT 上限，
    并仅从校验后的 AST 重新序列化输出无注释安全 SQL。
    """

    def __init__(
        self,
        limits: SqlReadonlySandboxLimits,
        *,
        dialect: str = DEFAULT_SQL_DIALECT,
        allowed_tables: frozenset[str] | None = None,
        allow_recursive_cte: bool = False,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        """
        功能说明：初始化只读 SQL 静态 AST 安全沙盒。

        参数：
            limits (SqlReadonlySandboxLimits): 查询长度、强制 LIMIT 与行数上限配置。
            dialect (str): sqlglot 解析与序列化方言，默认 'postgres'。
            allowed_tables (frozenset[str] | None): 可选物理表白名单（小写规范名）。
            allow_recursive_cte (bool): 是否允许 WITH RECURSIVE（默认 False 防 DoS）。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。
        """
        self._limits = limits
        self._dialect = dialect
        self._allowed_tables = (
            frozenset(tbl.strip().lower() for tbl in allowed_tables)
            if allowed_tables is not None
            else None
        )
        self._allow_recursive_cte = allow_recursive_cte
        self._audit_logger = audit_logger

    @classmethod
    def from_runtime_limits_yaml(
        cls,
        path: str | Path,
        *,
        dialect: str = DEFAULT_SQL_DIALECT,
        allowed_tables: frozenset[str] | None = None,
        allow_recursive_cte: bool = False,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> SqlSandbox:
        """
        功能说明：从 configs/runtime_limits.yaml 直接构造只读 SQL 沙盒实例。

        参数：
            path (str | Path): runtime_limits.yaml 文件路径。
            dialect (str): sqlglot 方言（如 'postgres' 或 'sqlite'）。
            allowed_tables (frozenset[str] | None): 可选物理表白名单。
            allow_recursive_cte (bool): 是否允许递归 CTE，默认 False。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。

        返回：
            SqlSandbox: 只读 SQL 沙盒实例。
        """
        runtime_cfg = RuntimeLimitsConfig.from_yaml(path)
        return cls(
            limits=runtime_cfg.sandboxes.sql_readonly,
            dialect=dialect,
            allowed_tables=allowed_tables,
            allow_recursive_cte=allow_recursive_cte,
            audit_logger=audit_logger,
        )

    def _parse_single_statement(
        self,
        sql: str,
    ) -> tuple[exp.Expression | None, SqlASTResult | None, str | None]:
        """功能说明：执行空字节、空串、长度上限与单语句解析前置门禁检查。"""
        if "\x00" in sql:
            return (
                None,
                SqlASTResult(
                    is_safe=False,
                    is_readonly=False,
                    violations=["SQL query must not contain null bytes."],
                ),
                "SQL_NULL_BYTE_FORBIDDEN",
            )

        stripped = sql.strip()
        if not stripped:
            return (
                None,
                SqlASTResult(
                    is_safe=False,
                    is_readonly=False,
                    violations=["SQL query must not be empty or whitespace-only."],
                ),
                "SQL_EMPTY_QUERY",
            )

        if len(sql) > self._limits.max_query_length_chars:
            return (
                None,
                SqlASTResult(
                    is_safe=False,
                    is_readonly=False,
                    violations=[
                        f"SQL length {len(sql)} exceeds "
                        f"max_query_length_chars={self._limits.max_query_length_chars}."
                    ],
                ),
                "SQL_LENGTH_LIMIT_EXCEEDED",
            )

        try:
            parsed = sqlglot.parse(stripped, read=self._dialect)
        except (ParseError, SqlglotError) as exc:
            return (
                None,
                SqlASTResult(
                    is_safe=False,
                    is_readonly=False,
                    violations=[f"SQL parse error: {exc}"],
                ),
                "SQL_PARSE_ERROR",
            )

        statements = [stmt for stmt in parsed if stmt is not None]
        if not statements:
            return (
                None,
                SqlASTResult(
                    is_safe=False,
                    is_readonly=False,
                    violations=["SQL contains no executable statements."],
                ),
                "SQL_EMPTY_QUERY",
            )

        if len(statements) > 1:
            return (
                None,
                SqlASTResult(
                    is_safe=False,
                    is_readonly=False,
                    violations=[
                        f"Multi-statement SQL is forbidden (found {len(statements)})."
                    ],
                ),
                "SQL_MULTI_STATEMENT_FORBIDDEN",
            )

        return statements[0].copy(), None, None

    def _scan_ast_security(
        self,
        root: exp.Expression,
        findings: _AstSecurityFindings,
    ) -> None:
        """功能说明：全树扫描根类型、DDL/DML、可写/递归 CTE、行锁与危险函数。"""
        assert findings.violations is not None
        if not isinstance(root, _ALLOWED_ROOT_TYPES):
            findings.is_readonly = False
            findings.violations.append(
                "Only read-only SELECT / UNION / INTERSECT / EXCEPT queries are "
                f"allowed; got {type(root).__name__}."
            )

        for node in root.walk():
            if isinstance(node, _FORBIDDEN_AST_NODE_TYPES):
                findings.is_readonly = False
                findings.violations.append(
                    f"Forbidden SQL AST node detected: {type(node).__name__}."
                )

            if (
                not self._allow_recursive_cte
                and isinstance(node, exp.With)
                and bool(node.args.get("recursive"))
            ):
                findings.has_recursive_cte = True
                findings.violations.append(
                    "WITH RECURSIVE CTE is forbidden in read-only sandbox (DoS guard)."
                )

            if isinstance(node, exp.Select):
                if node.args.get("into") is not None:
                    findings.is_readonly = False
                    findings.violations.append(
                        "SELECT INTO clause is forbidden in read-only sandbox."
                    )
                if node.args.get("locks"):
                    findings.is_readonly = False
                    findings.violations.append(
                        "Row locking clauses (FOR UPDATE / FOR SHARE) are forbidden."
                    )

            func_name = _extract_function_name(node)
            if func_name is not None and func_name in FORBIDDEN_SQL_FUNCTIONS:
                findings.has_forbidden_func = True
                if func_name in _WRITE_SIDE_EFFECT_FUNCTIONS:
                    findings.is_readonly = False
                findings.violations.append(
                    f"Forbidden SQL function detected: '{func_name}'."
                )

    def _extract_and_check_tables(
        self,
        root: exp.Expression,
        findings: _AstSecurityFindings,
    ) -> list[str]:
        """功能说明：按词法 CTE 作用域提取物理表，阻断系统表与非白名单表访问。"""
        assert findings.violations is not None
        physical_tables: set[str] = set()
        shadowed_system_ctes: set[str] = set()
        _collect_physical_tables_scoped(
            root,
            frozenset(),
            physical_tables,
            shadowed_system_ctes,
        )

        for alias in sorted(shadowed_system_ctes):
            findings.has_system_table = True
            findings.violations.append(
                f"CTE alias '{alias}' cannot shadow a forbidden system table."
            )

        sorted_tables = sorted(physical_tables)
        for full_name in sorted_tables:
            parts = full_name.split(".")
            table_name = parts[-1]
            schema_name = parts[-2] if len(parts) >= 2 else ""

            if (
                schema_name in FORBIDDEN_SYSTEM_SCHEMAS
                or table_name in FORBIDDEN_SYSTEM_TABLES
            ):
                findings.has_system_table = True
                findings.violations.append(
                    f"Access to system catalog/table '{full_name}' is forbidden."
                )
            elif (
                self._allowed_tables is not None
                and full_name not in self._allowed_tables
            ):
                findings.has_disallowed_table = True
                findings.violations.append(
                    f"Table '{full_name}' is not in the allowed_tables whitelist."
                )

        return sorted_tables

    def _apply_limit_policy(
        self,
        root: exp.Expression,
        findings: _AstSecurityFindings,
    ) -> int | None:
        """功能说明：强制注入默认 LIMIT、截断超大 LIMIT 并拒绝非正整数 LIMIT。"""
        assert findings.violations is not None
        if not isinstance(root, _ALLOWED_ROOT_TYPES):
            return None

        limit_node = root.args.get("limit")
        if limit_node is None:
            if not self._limits.enforce_limit:
                return None
            limit_applied = self._limits.default_max_rows
            root.set(
                "limit",
                exp.Limit(expression=exp.Literal.number(limit_applied)),
            )
            return limit_applied

        parsed_limit, is_non_positive = _extract_positive_limit(limit_node)
        if is_non_positive:
            findings.has_invalid_limit = True
            findings.violations.append("LIMIT must be a positive integer.")
            return None

        if parsed_limit is None or (
            self._limits.enforce_limit and parsed_limit > self._limits.default_max_rows
        ):
            if not self._limits.enforce_limit:
                return None
            limit_applied = self._limits.default_max_rows
            root.set(
                "limit",
                exp.Limit(expression=exp.Literal.number(limit_applied)),
            )
            return limit_applied

        return parsed_limit

    @staticmethod
    def _select_denial_reason_code(findings: _AstSecurityFindings) -> str:
        """功能说明：按风险严重度优先级映射拒绝审计原因码。"""
        if not findings.is_readonly:
            return "SQL_NON_READONLY_STATEMENT"
        if findings.has_recursive_cte:
            return "SQL_RECURSIVE_CTE_FORBIDDEN"
        if findings.has_forbidden_func:
            return "SQL_FORBIDDEN_FUNCTION"
        if findings.has_system_table:
            return "SQL_SYSTEM_TABLE_FORBIDDEN"
        if findings.has_disallowed_table:
            return "SQL_TABLE_NOT_ALLOWED"
        if findings.has_invalid_limit:
            return "SQL_INVALID_LIMIT"
        return "SQL_AST_VIOLATION"

    def validate_sql(
        self,
        sql: str,
        *,
        trace_id: str,
        case_id: str | None = None,
    ) -> SqlASTResult:
        """
        功能说明：执行完整只读 SQL 静态 AST 安全核验、LIMIT 规范化改写与审计落盘。

        参数：
            sql (str): 待校验的候选 SQL 字符串。
            trace_id (str): 全链路追踪 ID。
            case_id (str | None): 脱敏后的申请单号。

        返回：
            SqlASTResult: 安全判定、只读标记、规范化无注释 SQL、引用表与违规列表。
        """
        started = time.perf_counter()
        root, fail_result, fail_code = self._parse_single_statement(sql)
        if root is None or fail_result is not None or fail_code is not None:
            return self._finalize(
                trace_id=trace_id,
                case_id=case_id,
                result=fail_result or SqlASTResult(is_safe=False, is_readonly=False),
                reason_code=fail_code or "SQL_PARSE_ERROR",
                started=started,
            )

        findings = _AstSecurityFindings()
        self._scan_ast_security(root, findings)
        sorted_tables = self._extract_and_check_tables(root, findings)
        limit_applied = self._apply_limit_policy(root, findings)

        if findings.violations:
            return self._finalize(
                trace_id=trace_id,
                case_id=case_id,
                result=SqlASTResult(
                    is_safe=False,
                    is_readonly=findings.is_readonly,
                    sanitized_sql=None,
                    referenced_tables=sorted_tables,
                    limit_applied=None,
                    violations=findings.violations,
                ),
                reason_code=self._select_denial_reason_code(findings),
                started=started,
            )

        sanitized_sql = str(root.sql(dialect=self._dialect, comments=False))
        return self._finalize(
            trace_id=trace_id,
            case_id=case_id,
            result=SqlASTResult(
                is_safe=True,
                is_readonly=True,
                sanitized_sql=sanitized_sql,
                referenced_tables=sorted_tables,
                limit_applied=limit_applied,
                violations=[],
            ),
            reason_code="SQL_AST_SAFE",
            started=started,
        )

    def _finalize(
        self,
        *,
        trace_id: str,
        case_id: str | None,
        result: SqlASTResult,
        reason_code: str,
        started: float,
    ) -> SqlASTResult:
        """功能说明：向结构化审计记录器写入 SQL 沙盒核验结果并返回契约对象。"""
        if self._audit_logger is not None:
            action: GuardAction = "ALLOW" if result.is_safe else "DENY"
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self._audit_logger.log(
                trace_id=trace_id,
                case_id=case_id,
                component="sql_sandbox",
                action=action,
                reason_code=reason_code,
                latency_ms=latency_ms,
            )
        return result
