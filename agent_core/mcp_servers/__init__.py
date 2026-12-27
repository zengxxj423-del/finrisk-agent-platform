"""MCP 工具暴露层包（基于官方 mcp 2.3.0 Server 回调注入）。"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent_core.mcp_servers.credit_scoring_mcp import (
        SCORE_TOOL_DESCRIPTION,
        SCORE_TOOL_NAME,
        SCORE_TOOL_VERSION,
        SERVER_NAME,
        CreditScoringMcpService,
        McpToolBlockedError,
        McpToolValidationError,
        build_score_mcp_tool,
        build_score_tool_definition,
        create_mcp_server,
        pin_tool_lock_file,
        verify_tool_lock_file,
    )

__all__ = [
    "CreditScoringMcpService",
    "McpToolBlockedError",
    "McpToolValidationError",
    "SCORE_TOOL_DESCRIPTION",
    "SCORE_TOOL_NAME",
    "SCORE_TOOL_VERSION",
    "SERVER_NAME",
    "build_score_mcp_tool",
    "build_score_tool_definition",
    "create_mcp_server",
    "pin_tool_lock_file",
    "verify_tool_lock_file",
]


def __getattr__(name: str) -> Any:
    """
    功能说明：按 PEP 562 延迟导出 credit_scoring_mcp 公共符号，
    避免执行 python -m agent_core.mcp_servers.credit_scoring_mcp 时触发 runpy 告警。

    参数：
        name (str): 请求导入的包级符号名。

    返回：
        Any: credit_scoring_mcp 中对应的类、函数或常量。

    异常：
        AttributeError: 请求未声明导出的属性名时抛出。
    """
    if name in __all__:
        module = import_module("agent_core.mcp_servers.credit_scoring_mcp")
        return getattr(module, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
