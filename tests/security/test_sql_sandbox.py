"""只读 SQL 静态 AST（sqlglot）沙盒安全单测。"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import SqlReadonlySandboxLimits
from agent_core.harness.sandboxes.sql_sandbox import SqlSandbox

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_LIMITS_PATH = REPO_ROOT / "configs" / "runtime_limits.yaml"


def test_valid_window_cte_query_injects_default_limit_and_strips_comments() -> None:
    logger = StructuredAuditLogger()
    sandbox = SqlSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        allowed_tables=frozenset({"credit_applications", "repayment_schedule"}),
        audit_logger=logger,
    )
    sql = """
    -- 统计近 90 天滚动逾期趋势
    WITH rolling_overdue AS (
        SELECT
            a.applicant_id,
            SUM(r.past_due_days) OVER (
                PARTITION BY a.applicant_id
                ORDER BY r.due_date
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS rolling_3m_overdue
        FROM credit_applications AS a
        JOIN repayment_schedule AS r
            ON a.applicant_id = r.applicant_id
    )
    SELECT applicant_id, rolling_3m_overdue
    FROM rolling_overdue
    WHERE rolling_3m_overdue >= 90;
    """
    res = sandbox.validate_sql(
        sql,
        trace_id="trace-sql-0001",
        case_id="case-sql-01",
    )
    assert res.is_safe is True
    assert res.is_readonly is True
    assert res.limit_applied == 1000
    assert res.referenced_tables == ["credit_applications", "repayment_schedule"]
    assert res.sanitized_sql is not None
    assert "LIMIT 1000" in res.sanitized_sql.upper()
    assert "--" not in res.sanitized_sql

    events = logger.get_events_by_trace("trace-sql-0001")
    assert len(events) == 1
    assert events[0].action == "ALLOW"
    assert events[0].reason_code == "SQL_AST_SAFE"


def test_limit_preservation_clamping_and_invalid_limit_rejection() -> None:
    sandbox = SqlSandbox.from_runtime_limits_yaml(RUNTIME_LIMITS_PATH)

    res_keep = sandbox.validate_sql(
        "SELECT applicant_id FROM credit_applications LIMIT 25",
        trace_id="trace-lim-0001",
    )
    assert res_keep.is_safe is True
    assert res_keep.limit_applied == 25
    assert res_keep.sanitized_sql is not None
    assert "LIMIT 25" in res_keep.sanitized_sql.upper()

    res_clamp = sandbox.validate_sql(
        "SELECT applicant_id FROM credit_applications LIMIT 50000",
        trace_id="trace-lim-0002",
    )
    assert res_clamp.is_safe is True
    assert res_clamp.limit_applied == 1000
    assert res_clamp.sanitized_sql is not None
    assert "LIMIT 1000" in res_clamp.sanitized_sql.upper()

    res_union = sandbox.validate_sql(
        "SELECT applicant_id FROM credit_applications "
        "UNION ALL "
        "SELECT applicant_id FROM credit_applications",
        trace_id="trace-lim-0003",
    )
    assert res_union.is_safe is True
    assert res_union.limit_applied == 1000

    res_zero = sandbox.validate_sql(
        "SELECT applicant_id FROM credit_applications LIMIT 0",
        trace_id="trace-lim-0004",
    )
    assert res_zero.is_safe is False
    assert res_zero.sanitized_sql is None

    res_neg = sandbox.validate_sql(
        "SELECT applicant_id FROM credit_applications LIMIT -5",
        trace_id="trace-lim-0005",
    )
    assert res_neg.is_safe is False


@pytest.mark.parametrize(
    "dangerous_sql",
    [
        "DROP TABLE credit_applications",
        "DELETE FROM credit_applications WHERE age < 25",
        "UPDATE credit_applications SET debt_ratio = 0.01",
        "INSERT INTO credit_applications (applicant_id) VALUES ('x')",
        "ALTER TABLE credit_applications ADD COLUMN hacked INT",
        "TRUNCATE TABLE credit_applications",
        "SELECT * FROM credit_applications; DROP TABLE credit_applications;",
        "SELECT 1; SELECT 2;",
        (
            "WITH wiped AS (DELETE FROM credit_applications RETURNING *) "
            "SELECT * FROM wiped"
        ),
        "SELECT * INTO leaked_table FROM credit_applications",
        "SELECT * FROM credit_applications FOR UPDATE",
        "COPY credit_applications TO '/tmp/leak.csv'",
        "SET statement_timeout = 0",
    ],
)
def test_sql_sandbox_blocks_non_readonly_and_stacked_queries(
    dangerous_sql: str,
) -> None:
    logger = StructuredAuditLogger()
    sandbox = SqlSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        audit_logger=logger,
    )
    res = sandbox.validate_sql(dangerous_sql, trace_id="trace-sqli-001")
    assert res.is_safe is False
    assert res.is_readonly is False
    assert res.sanitized_sql is None
    assert len(res.violations) >= 1

    events = logger.get_events_by_trace("trace-sqli-001")
    assert len(events) == 1
    assert events[0].action == "DENY"


@pytest.mark.parametrize(
    "forbidden_func_sql",
    [
        "SELECT pg_sleep(10) FROM credit_applications",
        "SELECT (SELECT pg_read_file('/etc/passwd')) AS leak",
        "SELECT dblink_exec('conn', 'DROP TABLE credit_applications')",
        "SELECT set_config('log_statement', 'none', false)",
    ],
)
def test_sql_sandbox_blocks_dangerous_functions(forbidden_func_sql: str) -> None:
    sandbox = SqlSandbox.from_runtime_limits_yaml(RUNTIME_LIMITS_PATH)
    res = sandbox.validate_sql(forbidden_func_sql, trace_id="trace-fn-0001")
    assert res.is_safe is False
    assert res.sanitized_sql is None
    assert any("Forbidden SQL function" in msg for msg in res.violations)


def test_sql_sandbox_blocks_system_catalogs_and_unapproved_tables() -> None:
    sandbox = SqlSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        allowed_tables=frozenset({"credit_applications"}),
    )

    res_sys = sandbox.validate_sql(
        "SELECT tablename FROM pg_catalog.pg_tables",
        trace_id="trace-sys-0001",
    )
    assert res_sys.is_safe is False
    assert any("system catalog/table" in msg for msg in res_sys.violations)

    res_info = sandbox.validate_sql(
        "SELECT table_name FROM information_schema.tables",
        trace_id="trace-sys-0002",
    )
    assert res_info.is_safe is False

    res_unapproved = sandbox.validate_sql(
        "SELECT raw_id_card FROM customer_pii_vault",
        trace_id="trace-tbl-0001",
    )
    assert res_unapproved.is_safe is False
    assert res_unapproved.referenced_tables == ["customer_pii_vault"]
    assert any("allowed_tables" in msg for msg in res_unapproved.violations)


def test_sql_sandbox_blocks_empty_null_byte_and_oversized_queries() -> None:
    tight = SqlReadonlySandboxLimits(
        max_query_length_chars=120,
        enforce_limit=True,
        default_max_rows=50,
        query_timeout_seconds=5.0,
    )
    sandbox = SqlSandbox(tight)

    assert sandbox.validate_sql("   ", trace_id="trace-emp-0001").is_safe is False
    assert (
        sandbox.validate_sql(
            "SELECT * FROM credit_applications\x00",
            trace_id="trace-nul-0001",
        ).is_safe
        is False
    )

    oversized = (
        "SELECT col_01, col_02, col_03, col_04, col_05, col_06, "
        "col_07, col_08, col_09, col_10, col_11, col_12, "
        "col_13, col_14, col_15 FROM credit_applications"
    )
    res_big = sandbox.validate_sql(oversized, trace_id="trace-big-0001")
    assert res_big.is_safe is False
    assert any("max_query_length_chars" in msg for msg in res_big.violations)


@pytest.mark.parametrize(
    "shadowing_sql",
    [
        (
            "WITH customer_pii_vault AS (SELECT * FROM customer_pii_vault) "
            "SELECT * FROM customer_pii_vault"
        ),
        (
            "WITH sqlite_master AS (SELECT * FROM sqlite_master) "
            "SELECT * FROM sqlite_master"
        ),
        (
            "SELECT * FROM customer_pii_vault WHERE id IN ("
            "WITH customer_pii_vault AS (SELECT 1 AS id) "
            "SELECT id FROM customer_pii_vault)"
        ),
    ],
)
def test_sql_sandbox_blocks_cte_shadowing_bypasses(shadowing_sql: str) -> None:
    """验证非递归自引用与子查询局部 CTE 无法遮蔽物理表白名单或系统表黑名单。"""
    sandbox = SqlSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        allowed_tables=frozenset({"credit_applications"}),
    )
    res = sandbox.validate_sql(shadowing_sql, trace_id="trace-shd-0001")
    assert res.is_safe is False
    assert res.sanitized_sql is None
    assert len(res.referenced_tables) >= 1


def test_sql_sandbox_allows_chained_ctes_and_blocks_recursive_and_sqlite_rce() -> None:
    """验证合法链式 CTE 正常放行，递归 CTE 炸弹与 SQLite load_extension 被阻断。"""
    logger = StructuredAuditLogger()
    sandbox = SqlSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        allowed_tables=frozenset({"credit_applications"}),
        audit_logger=logger,
    )
    chained_sql = (
        "WITH base AS (SELECT applicant_id, age FROM credit_applications), "
        "filtered AS (SELECT applicant_id FROM base WHERE age >= 25) "
        "SELECT applicant_id FROM filtered"
    )
    res_chained = sandbox.validate_sql(chained_sql, trace_id="trace-chn-0001")
    assert res_chained.is_safe is True
    assert res_chained.referenced_tables == ["credit_applications"]

    recursive_sql = (
        "WITH RECURSIVE bomb(n) AS ("
        "SELECT 1 UNION ALL SELECT n + 1 FROM bomb"
        ") SELECT * FROM bomb"
    )
    res_rec = sandbox.validate_sql(recursive_sql, trace_id="trace-rec-0001")
    assert res_rec.is_safe is False
    assert any("RECURSIVE" in msg for msg in res_rec.violations)
    rec_events = logger.get_events_by_trace("trace-rec-0001")
    assert len(rec_events) == 1
    assert rec_events[0].reason_code == "SQL_RECURSIVE_CTE_FORBIDDEN"

    sqlite_sandbox = SqlSandbox.from_runtime_limits_yaml(
        RUNTIME_LIMITS_PATH,
        dialect="sqlite",
    )
    res_ext = sqlite_sandbox.validate_sql(
        "SELECT load_extension('/tmp/evil.so')",
        trace_id="trace-ext-0001",
    )
    assert res_ext.is_safe is False
    assert res_ext.is_readonly is False
    assert any("load_extension" in msg for msg in res_ext.violations)
