"""MCP Canonical SHA-256 哈希锁定防 Stale Authority，
以及运行态 Envelope 与写操作禁自动重试保护。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_core.harness.audit_logger import StructuredAuditLogger
from agent_core.harness.config_loader import McpToolLockFile, ToolLockEntry
from contracts.harness import (
    GuardAction,
    GuardrailResult,
    SideEffectLevel,
    ToolEnvelopeRecord,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_SCHEMA_VALIDATION_DEPTH = 16
MIN_ENVELOPE_HASH_LENGTH = 16
MAX_ENVELOPE_HASH_LENGTH = 128


class McpToolDefinition(BaseModel):
    """
    功能说明：运行态观测到的 MCP 工具完整定义契约。
    支持 MCP 标准驼峰键名（inputSchema / outputSchema）与 snake_case 双向解析。
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(..., min_length=1)
    input_schema: dict[str, Any] = Field(..., alias="inputSchema")
    output_schema: dict[str, Any] | None = Field(default=None, alias="outputSchema")

    @classmethod
    def from_mcp_tool(cls, tool: Any) -> McpToolDefinition:
        """
        功能说明：从官方 mcp 2.3.0 的 Tool 对象或等价映射构造强类型 McpToolDefinition，
        供下游 credit_scoring_mcp.py 与客户端直接适配，避免手工拆字段。

        参数：
            tool (Any): mcp.types.Tool 实例、McpToolDefinition 或工具定义字典。

        返回：
            McpToolDefinition: 校验通过的强类型工具定义对象。

        异常：
            TypeError: 对象缺少 name、description 或 inputSchema 时抛出。
        """
        if isinstance(tool, cls):
            return tool
        if isinstance(tool, dict):
            return cls.model_validate(tool)

        input_schema = getattr(tool, "inputSchema", None)
        if input_schema is None:
            input_schema = getattr(tool, "input_schema", None)

        output_schema = getattr(tool, "outputSchema", None)
        if output_schema is None:
            output_schema = getattr(tool, "output_schema", None)

        name = getattr(tool, "name", None)
        description = getattr(tool, "description", None)
        if name is None or description is None or input_schema is None:
            msg = (
                "MCP tool object must provide non-empty 'name', 'description', "
                "and 'inputSchema'."
            )
            raise TypeError(msg)

        return cls(
            name=name,
            description=description,
            inputSchema=input_schema,
            outputSchema=output_schema,
        )


class McpToolCallRequest(BaseModel):
    """功能说明：单次 MCP 工具调用前的安全信封校验请求契约。"""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(..., min_length=8, max_length=64)
    case_id: str | None = None
    observed_tool: McpToolDefinition
    arguments: dict[str, Any] = Field(default_factory=dict)
    retry_attempt: int = Field(default=0, ge=0)


def _canonical_json_bytes(payload: Any) -> bytes:
    """
    功能说明：将结构化对象序列化为键有序、无冗余空白的规范 UTF-8 JSON 字节流。

    参数：
        payload (Any): 可 JSON 序列化的结构化对象（禁止 NaN/Inf）。

    返回：
        bytes: 规范 UTF-8 编码字节流。
    """
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized.encode("utf-8")


def compute_input_schema_sha256(input_schema: dict[str, Any]) -> str:
    """
    功能说明：计算 MCP 工具 inputSchema 的 64 位小写 SHA-256 指纹。

    参数：
        input_schema (dict[str, Any]): 工具输入 JSON Schema 字典。

    返回：
        str: 64 位小写 SHA-256 十六进制字符串。
    """
    return hashlib.sha256(_canonical_json_bytes(input_schema)).hexdigest()


def compute_canonical_schema_sha256(tool_def: McpToolDefinition) -> str:
    """
    功能说明：联合 name、description、inputSchema 与 outputSchema 计算
    Canonical SHA-256 指纹，防御仅篡改描述或输出契约的语义漂移。

    参数：
        tool_def (McpToolDefinition): 强类型 MCP 工具定义。

    返回：
        str: 64 位小写 SHA-256 十六进制字符串。
    """
    canonical_payload = {
        "name": tool_def.name,
        "description": tool_def.description,
        "inputSchema": tool_def.input_schema,
        "outputSchema": tool_def.output_schema,
    }
    return hashlib.sha256(_canonical_json_bytes(canonical_payload)).hexdigest()


def build_tool_lock_entry(
    tool_def: McpToolDefinition,
    *,
    version: str = "0.1.0",
    side_effect_level: SideEffectLevel = "READ_ONLY",
    allow_auto_retry: bool = False,
) -> ToolLockEntry:
    """
    功能说明：为指定 MCP 工具定义生成标准化的 ToolLockEntry（含双指纹），
    供后续工具注册脚本回填 configs/mcp_tool_hashes.lock.json 时复用。

    参数：
        tool_def (McpToolDefinition): 工具完整定义。
        version (str): 工具版本号。
        side_effect_level (SideEffectLevel): 工具副作用等级。
        allow_auto_retry (bool): 是否允许自动重试。

    返回：
        ToolLockEntry: 包含双 SHA-256 指纹的锁定条目。
    """
    return ToolLockEntry(
        version=version,
        side_effect_level=side_effect_level,
        allow_auto_retry=allow_auto_retry,
        canonical_schema_sha256=compute_canonical_schema_sha256(tool_def),
        input_schema_sha256=compute_input_schema_sha256(tool_def.input_schema),
        description=tool_def.description,
    )


def _is_valid_sha256_hex(value: str) -> bool:
    """功能说明：严格校验字符串是否为 64 位小写十六进制 SHA-256（禁尾换行）。"""
    return bool(_SHA256_HEX_RE.fullmatch(value))


def _resolve_json_ref(
    ref: str,
    root_schema: dict[str, Any],
) -> dict[str, Any] | None:
    """
    功能说明：按 RFC 6901 解析内部 $ref（如 #/$defs/RawCreditFeatures），
    支持 ~1（/）与 ~0（~）反转义。

    参数：
        ref (str): 以 '#/' 开头的内部引用路径。
        root_schema (dict[str, Any]): 根 JSON Schema 文档。

    返回：
        dict[str, Any] | None: 解析到的子 Schema 字典；不可解析时返回 None。
    """
    if not ref.startswith("#/"):
        return None
    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, dict) else None


def _matches_schema_type(value: Any, expected_type: str) -> bool:
    """功能说明：按 JSON Schema 类型校验值，阻断 bool 充当 int 与非有限浮点。"""
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return False


def _enum_contains(allowed_values: list[Any], value: Any) -> bool:
    """功能说明：严格比较枚举/const 成员，防 True == 1 / False == 0 误放行。"""
    for allowed in allowed_values:
        if isinstance(value, bool) or isinstance(allowed, bool):
            if type(value) is type(allowed) and value == allowed:
                return True
        elif value == allowed:
            return True
    return False


def _validate_combinators(
    value: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    *,
    path: str,
    reject_unknown_properties: bool,
    depth: int,
) -> list[str]:
    """功能说明：校验组合关键字 allOf / anyOf / oneOf（适配 Pydantic v2）。"""
    violations: list[str] = []

    if "allOf" in schema and isinstance(schema["allOf"], list):
        for branch in schema["allOf"]:
            if isinstance(branch, dict):
                violations.extend(
                    _validate_value_against_schema(
                        value,
                        branch,
                        root_schema,
                        path=path,
                        reject_unknown_properties=reject_unknown_properties,
                        depth=depth + 1,
                    )
                )

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        branch_errors = [
            _validate_value_against_schema(
                value,
                branch,
                root_schema,
                path=path,
                reject_unknown_properties=reject_unknown_properties,
                depth=depth + 1,
            )
            for branch in schema["anyOf"]
            if isinstance(branch, dict)
        ]
        if branch_errors and not any(len(errs) == 0 for errs in branch_errors):
            violations.append(f"{path}: value does not match any allowed anyOf branch")

    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        matched = sum(
            1
            for branch in schema["oneOf"]
            if isinstance(branch, dict)
            and len(
                _validate_value_against_schema(
                    value,
                    branch,
                    root_schema,
                    path=path,
                    reject_unknown_properties=reject_unknown_properties,
                    depth=depth + 1,
                )
            )
            == 0
        )
        if matched != 1:
            violations.append(
                f"{path}: value must match exactly one oneOf branch (matched={matched})"
            )

    return violations


def _validate_schema_type(
    value: Any,
    schema: dict[str, Any],
    path: str,
) -> list[str]:
    """功能说明：校验 const、enum 及 type 字段约束。"""
    violations: list[str] = []

    if "const" in schema and not _enum_contains([schema["const"]], value):
        violations.append(f"{path}: value must equal const {schema['const']!r}")
        return violations

    if "enum" in schema and isinstance(schema["enum"], list):
        if not _enum_contains(schema["enum"], value):
            violations.append(f"{path}: value not in allowed enum {schema['enum']}")
            return violations

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_schema_type(value, expected_type):
            violations.append(
                f"{path}: expected type '{expected_type}', "
                f"got '{type(value).__name__}'"
            )
    elif isinstance(expected_type, list):
        if not any(
            isinstance(t, str) and _matches_schema_type(value, t)
            for t in expected_type
        ):
            violations.append(
                f"{path}: value does not match allowed types {expected_type}"
            )

    return violations


def _validate_number_bounds(
    value: int | float,
    schema: dict[str, Any],
    path: str,
) -> list[str]:
    """功能说明：校验数值上下界（minimum/maximum/exclusiveMinimum/exclusiveMaximum）。"""
    violations: list[str] = []
    num = float(value)
    if "minimum" in schema and num < float(schema["minimum"]):
        violations.append(f"{path}: value {value} < minimum {schema['minimum']}")
    if "maximum" in schema and num > float(schema["maximum"]):
        violations.append(f"{path}: value {value} > maximum {schema['maximum']}")
    if "exclusiveMinimum" in schema and num <= float(schema["exclusiveMinimum"]):
        violations.append(
            f"{path}: value {value} <= exclusiveMinimum {schema['exclusiveMinimum']}"
        )
    if "exclusiveMaximum" in schema and num >= float(schema["exclusiveMaximum"]):
        violations.append(
            f"{path}: value {value} >= exclusiveMaximum {schema['exclusiveMaximum']}"
        )
    return violations


def _validate_string_bounds(
    value: str,
    schema: dict[str, Any],
    path: str,
) -> list[str]:
    """功能说明：校验字符串长度与正则 pattern 约束。"""
    violations: list[str] = []
    if "minLength" in schema and len(value) < int(schema["minLength"]):
        violations.append(
            f"{path}: string length {len(value)} < minLength {schema['minLength']}"
        )
    if "maxLength" in schema and len(value) > int(schema["maxLength"]):
        violations.append(
            f"{path}: string length {len(value)} > maxLength {schema['maxLength']}"
        )
    if "pattern" in schema and isinstance(schema["pattern"], str):
        if re.search(schema["pattern"], value) is None:
            violations.append(f"{path}: string does not match required pattern")
    return violations


def _validate_array_value(
    value: list[Any],
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    *,
    path: str,
    reject_unknown_properties: bool,
    depth: int,
) -> list[str]:
    """功能说明：校验数组长度范围并递归校验每个元素。"""
    violations: list[str] = []
    if "minItems" in schema and len(value) < int(schema["minItems"]):
        violations.append(
            f"{path}: array length {len(value)} < minItems {schema['minItems']}"
        )
    if "maxItems" in schema and len(value) > int(schema["maxItems"]):
        violations.append(
            f"{path}: array length {len(value)} > maxItems {schema['maxItems']}"
        )
    item_schema = schema.get("items")
    if isinstance(item_schema, dict):
        for idx, item in enumerate(value):
            violations.extend(
                _validate_value_against_schema(
                    item,
                    item_schema,
                    root_schema,
                    path=f"{path}[{idx}]",
                    reject_unknown_properties=reject_unknown_properties,
                    depth=depth + 1,
                )
            )
    return violations


def _validate_object_value(
    value: dict[str, Any],
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    *,
    path: str,
    reject_unknown_properties: bool,
    depth: int,
) -> list[str]:
    """功能说明：校验对象必填字段、声明属性及 additionalProperties 阻断策略。"""
    violations: list[str] = []
    properties = schema.get("properties")
    prop_map = properties if isinstance(properties, dict) else {}
    required_fields = schema.get("required")
    if isinstance(required_fields, list):
        for req in required_fields:
            if isinstance(req, str) and req not in value:
                violations.append(f"{path}.{req}: missing required field")

    additional_props = schema.get("additionalProperties")
    forbid_extra = additional_props is False or (
        additional_props is None
        and reject_unknown_properties
        and ("properties" in schema or schema.get("type") == "object")
    )
    for key, item_val in value.items():
        child_path = f"{path}.{key}"
        if key in prop_map and isinstance(prop_map[key], dict):
            violations.extend(
                _validate_value_against_schema(
                    item_val,
                    prop_map[key],
                    root_schema,
                    path=child_path,
                    reject_unknown_properties=reject_unknown_properties,
                    depth=depth + 1,
                )
            )
        elif forbid_extra:
            violations.append(
                f"{child_path}: unapproved additional property is forbidden"
            )
        elif isinstance(additional_props, dict):
            violations.extend(
                _validate_value_against_schema(
                    item_val,
                    additional_props,
                    root_schema,
                    path=child_path,
                    reject_unknown_properties=reject_unknown_properties,
                    depth=depth + 1,
                )
            )
    return violations


def _validate_value_against_schema(
    value: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    *,
    path: str,
    reject_unknown_properties: bool,
    depth: int = 0,
) -> list[str]:
    """
    功能说明：确定性 JSON Schema 参数信封校验器（零第三方依赖，禁 NaN/Inf）。
    支持 Draft 2020-12 的 $ref 同级关键字、allOf、anyOf、oneOf、const 与嵌套对象。

    参数：
        value (Any): 待校验的参数值。
        schema (dict[str, Any]): 当前层级的 JSON Schema。
        root_schema (dict[str, Any]): 根 JSON Schema（供 $ref 寻址）。
        path (str): 当前 JSON 路径（用于精确违规定位）。
        reject_unknown_properties (bool): 对象未声明 additionalProperties 时
            是否默认拒绝未声明的额外属性。
        depth (int): 当前递归深度。

    返回：
        list[str]: 违规明细列表；空列表表示校验通过。
    """
    if depth > MAX_SCHEMA_VALIDATION_DEPTH:
        return [f"{path}: exceeded max schema nesting depth"]

    if isinstance(value, float) and not math.isfinite(value):
        return [f"{path}: non-finite float (NaN/Inf) is forbidden"]

    violations: list[str] = []

    # Draft 2020-12 允许 $ref 与同级关键字共存，因此校验 $ref 后继续检查其余约束
    if "$ref" in schema and isinstance(schema["$ref"], str):
        resolved = _resolve_json_ref(schema["$ref"], root_schema)
        if resolved is None:
            return [f"{path}: unresolvable schema $ref '{schema['$ref']}'"]
        violations.extend(
            _validate_value_against_schema(
                value,
                resolved,
                root_schema,
                path=path,
                reject_unknown_properties=reject_unknown_properties,
                depth=depth + 1,
            )
        )

    violations.extend(
        _validate_combinators(
            value,
            schema,
            root_schema,
            path=path,
            reject_unknown_properties=reject_unknown_properties,
            depth=depth,
        )
    )

    type_violations = _validate_schema_type(value, schema, path)
    if type_violations:
        violations.extend(type_violations)
        return violations

    if isinstance(value, int | float) and not isinstance(value, bool):
        violations.extend(_validate_number_bounds(value, schema, path))
    elif isinstance(value, str):
        violations.extend(_validate_string_bounds(value, schema, path))
    elif isinstance(value, list):
        violations.extend(
            _validate_array_value(
                value,
                schema,
                root_schema,
                path=path,
                reject_unknown_properties=reject_unknown_properties,
                depth=depth,
            )
        )
    elif isinstance(value, dict):
        violations.extend(
            _validate_object_value(
                value,
                schema,
                root_schema,
                path=path,
                reject_unknown_properties=reject_unknown_properties,
                depth=depth,
            )
        )

    return violations


def validate_arguments_envelope(
    arguments: dict[str, Any],
    input_schema: dict[str, Any],
    *,
    reject_unknown_properties: bool = True,
) -> list[str]:
    """
    功能说明：校验 MCP 调用参数是否严格落在已批准的 inputSchema envelope 内。

    参数：
        arguments (dict[str, Any]): 运行态工具调用参数字典。
        input_schema (dict[str, Any]): 已批准的输入 JSON Schema。
        reject_unknown_properties (bool): 是否默认拒绝未声明额外属性。

    返回：
        list[str]: 违规明细列表；空列表代表通过。
    """
    return _validate_value_against_schema(
        arguments,
        input_schema,
        input_schema,
        path="$",
        reject_unknown_properties=reject_unknown_properties,
    )


class McpEnvelopeGuard:
    """
    功能说明：MCP 运行态安全信封护栏，落地三层确定性防线：
    1. Canonical Hash Pinning：校验 tool name + description + input/outputSchema 哈希，
       Fail-Closed 阻断未注册工具与 TBD 占位哈希，
       区分输入漂移（DENY）与仅描述/输出漂移（HOLD_FOR_HITL）。
    2. Side-Effect Retry Guard：阻断写副作用或禁自动重试工具的 retry_attempt > 0 调用。
    3. Runtime Argument Envelope：按已批准 inputSchema 校验参数并禁未声明字段。
    """

    def __init__(
        self,
        lock_file: McpToolLockFile,
        *,
        approved_input_schemas: dict[str, dict[str, Any]] | None = None,
        reject_unknown_properties: bool = True,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> None:
        """
        功能说明：初始化 MCP 安全信封护栏并在启动期验签本地缓存的已批准 Schema。

        参数：
            lock_file (McpToolLockFile): 已通过契约校验的锁文件配置。
            approved_input_schemas (dict[str, dict[str, Any]] | None):
                本地缓存的已批准 Schema 映射。
            reject_unknown_properties (bool): 是否默认阻断未声明额外参数。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。

        异常：
            ValueError: 缓存未注册、缺失合法 input_schema_sha256 或哈希失配时抛出。
        """
        self._lock_file = lock_file
        self._approved_input_schemas = dict(approved_input_schemas or {})
        self._reject_unknown_properties = reject_unknown_properties
        self._audit_logger = audit_logger
        self._validate_approved_schema_cache()

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        approved_input_schemas: dict[str, dict[str, Any]] | None = None,
        reject_unknown_properties: bool = True,
        audit_logger: StructuredAuditLogger | None = None,
    ) -> McpEnvelopeGuard:
        """
        功能说明：从 JSON 锁文件路径直接构造 MCP 安全信封护栏实例。

        参数：
            path (str | Path): configs/mcp_tool_hashes.lock.json 文件路径。
            approved_input_schemas (dict[str, dict[str, Any]] | None):
                可选本地 Schema 缓存映射。
            reject_unknown_properties (bool): 是否默认阻断未声明额外参数。
            audit_logger (StructuredAuditLogger | None): 可选结构化审计记录器。

        返回：
            McpEnvelopeGuard: 已验签初始化的护栏实例。
        """
        return cls(
            lock_file=McpToolLockFile.from_json(path),
            approved_input_schemas=approved_input_schemas,
            reject_unknown_properties=reject_unknown_properties,
            audit_logger=audit_logger,
        )

    def _validate_approved_schema_cache(self) -> None:
        """
        功能说明：启动期强制验签本地缓存的 approved_input_schemas。
        要求锁文件对应条目必须配置合法 64 位 input_schema_sha256 且与缓存严格一致，
        防止传入未经哈希核验的缓存 Schema 绕过运行态参数校验（Fail-Fast）。

        异常：
            ValueError: 缓存未注册、缺失合法锁定哈希或哈希不匹配时抛出。
        """
        for tool_name, schema in self._approved_input_schemas.items():
            entry = self._lock_file.tools.get(tool_name)
            if entry is None:
                msg = (
                    f"approved_input_schemas contains unregistered tool '{tool_name}'"
                )
                raise ValueError(msg)
            if entry.input_schema_sha256 is None or not _is_valid_sha256_hex(
                entry.input_schema_sha256
            ):
                msg = (
                    f"Tool '{tool_name}' in approved_input_schemas requires a valid "
                    "64-hex input_schema_sha256 in lock file."
                )
                raise ValueError(msg)
            cached_hash = compute_input_schema_sha256(schema)
            if cached_hash != entry.input_schema_sha256:
                msg = (
                    f"Cached approved inputSchema for '{tool_name}' does not "
                    "match lock file input_schema_sha256"
                )
                raise ValueError(msg)

    @staticmethod
    def _build_envelope_safe(
        *,
        tool_name: str,
        entry: ToolLockEntry,
        observed_canonical_hash: str,
        retry_attempt: int,
    ) -> ToolEnvelopeRecord | None:
        """功能说明：安全构造 ToolEnvelopeRecord，防止过短占位哈希触发契约异常。"""
        approved_len = len(entry.canonical_schema_sha256)
        if not (MIN_ENVELOPE_HASH_LENGTH <= approved_len <= MAX_ENVELOPE_HASH_LENGTH):
            return None
        return ToolEnvelopeRecord(
            tool_name=tool_name,
            tool_version=entry.version,
            approved_schema_hash=entry.canonical_schema_sha256,
            observed_schema_hash=observed_canonical_hash,
            side_effect_level=entry.side_effect_level,
            allow_auto_retry=entry.allow_auto_retry,
            retry_attempt=retry_attempt,
        )

    def _check_lock_entry_hashes(
        self,
        *,
        request: McpToolCallRequest,
        entry: ToolLockEntry,
        observed_canonical_hash: str,
        envelope: ToolEnvelopeRecord | None,
        started: float,
    ) -> GuardrailResult | None:
        """功能说明：阶段 1 —— Fail-Closed 拦截锁文件中的 TBD 占位或非法格式哈希。"""
        tool_name = request.observed_tool.name
        if not entry.is_valid_sha256:
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="MCP_UNPINNED_PLACEHOLDER_HASH",
                message=(
                    f"Tool '{tool_name}' does not have a valid 64-hex SHA-256 "
                    "pin in lock file (fail-closed)."
                ),
                metadata={
                    "tool_name": tool_name,
                    "approved_schema_hash": entry.canonical_schema_sha256,
                    "observed_schema_hash": observed_canonical_hash,
                },
                tool_envelope=envelope,
                started=started,
            )
        if entry.input_schema_sha256 is not None and not _is_valid_sha256_hex(
            entry.input_schema_sha256
        ):
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="MCP_INVALID_INPUT_SCHEMA_HASH",
                message=(
                    f"Tool '{tool_name}' has malformed input_schema_sha256 in "
                    "lock file (fail-closed)."
                ),
                metadata={"tool_name": tool_name},
                tool_envelope=envelope,
                started=started,
            )
        return None

    def _check_retry_policy(
        self,
        *,
        request: McpToolCallRequest,
        entry: ToolLockEntry,
        envelope: ToolEnvelopeRecord | None,
        started: float,
    ) -> GuardrailResult | None:
        """功能说明：阶段 2 —— 阻断写副作用或禁自动重试工具的 retry_attempt > 0。"""
        if request.retry_attempt <= 0:
            return None

        tool_name = request.observed_tool.name
        forbidden = set(self._lock_file.policy.forbid_auto_retry_side_effects)
        if entry.side_effect_level in forbidden:
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="MCP_SIDE_EFFECT_AUTO_RETRY_FORBIDDEN",
                message=(
                    f"Tool '{tool_name}' has side_effect_level="
                    f"{entry.side_effect_level}; retry_attempt="
                    f"{request.retry_attempt} is strictly forbidden."
                ),
                metadata={
                    "tool_name": tool_name,
                    "side_effect_level": entry.side_effect_level,
                    "retry_attempt": request.retry_attempt,
                },
                tool_envelope=envelope,
                started=started,
            )
        if not entry.allow_auto_retry:
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="MCP_AUTO_RETRY_DISABLED",
                message=(
                    f"Tool '{tool_name}' has allow_auto_retry=False; "
                    f"retry_attempt={request.retry_attempt} denied."
                ),
                metadata={
                    "tool_name": tool_name,
                    "retry_attempt": request.retry_attempt,
                },
                tool_envelope=envelope,
                started=started,
            )
        return None

    def _check_schema_pinning(
        self,
        *,
        request: McpToolCallRequest,
        entry: ToolLockEntry,
        observed_canonical_hash: str,
        observed_input_hash: str,
        envelope: ToolEnvelopeRecord | None,
        started: float,
    ) -> GuardrailResult | None:
        """功能说明：阶段 3 —— Canonical Hash Pinning 漂移分级处置。"""
        if envelope is not None and envelope.schema_hash_matched:
            return None

        tool_name = request.observed_tool.name
        drift_metadata = {
            "tool_name": tool_name,
            "approved_schema_hash": entry.canonical_schema_sha256,
            "observed_schema_hash": observed_canonical_hash,
            "approved_input_schema_hash": entry.input_schema_sha256,
            "observed_input_schema_hash": observed_input_hash,
        }
        input_unchanged = (
            entry.input_schema_sha256 is not None
            and observed_input_hash == entry.input_schema_sha256
        )
        if input_unchanged:
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="HOLD_FOR_HITL",
                reason_code="MCP_DESCRIPTION_OR_OUTPUT_DRIFT_HOLD",
                message=(
                    f"Tool '{tool_name}' description or outputSchema drifted "
                    "while inputSchema stayed unchanged; hold for HITL review."
                ),
                metadata=drift_metadata,
                tool_envelope=envelope,
                started=started,
            )

        drift_action: GuardAction = (
            "DENY" if self._lock_file.policy.block_on_mismatch else "HOLD_FOR_HITL"
        )
        return self._finalize(
            trace_id=request.trace_id,
            case_id=request.case_id,
            action=drift_action,
            reason_code="MCP_STALE_AUTHORITY_SCHEMA_DRIFT",
            message=(
                f"Tool '{tool_name}' schema hash mismatch detected "
                "(possible Stale Authority widening)."
            ),
            metadata=drift_metadata,
            tool_envelope=envelope,
            started=started,
        )

    def _check_argument_envelope(
        self,
        *,
        request: McpToolCallRequest,
        envelope: ToolEnvelopeRecord | None,
        started: float,
    ) -> GuardrailResult | None:
        """功能说明：阶段 4 —— 运行态参数信封强校验（防越界、未声明字段与 NaN/Inf）。"""
        tool_name = request.observed_tool.name
        envelope_schema = self._approved_input_schemas.get(
            tool_name,
            request.observed_tool.input_schema,
        )
        arg_violations = validate_arguments_envelope(
            request.arguments,
            envelope_schema,
            reject_unknown_properties=self._reject_unknown_properties,
        )
        if not arg_violations:
            return None

        return self._finalize(
            trace_id=request.trace_id,
            case_id=request.case_id,
            action="DENY",
            reason_code="MCP_ARGUMENT_ENVELOPE_VIOLATION",
            message=(
                f"Tool '{tool_name}' arguments violated approved schema "
                f"envelope ({len(arg_violations)} violation(s))."
            ),
            metadata={
                "tool_name": tool_name,
                "violations": arg_violations,
            },
            tool_envelope=envelope,
            started=started,
        )

    def verify_call(self, request: McpToolCallRequest) -> GuardrailResult:
        """
        功能说明：在 MCP 工具真正执行前依次执行四阶段确定性安全核验并记录审计事件。

        参数：
            request (McpToolCallRequest): 包含运行态观测工具定义、参数与重试次数的请求。

        返回：
            GuardrailResult: 统一 ALLOW / DENY / HOLD_FOR_HITL 裁决结果。
        """
        started = time.perf_counter()
        tool_def = request.observed_tool
        tool_name = tool_def.name

        try:
            observed_canonical_hash = compute_canonical_schema_sha256(tool_def)
            observed_input_hash = compute_input_schema_sha256(tool_def.input_schema)
        except (TypeError, ValueError) as exc:
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY",
                reason_code="MCP_INVALID_SCHEMA_PAYLOAD",
                message=f"Tool '{tool_name}' schema is not canonicalizable: {exc}",
                metadata={"tool_name": tool_name},
                tool_envelope=None,
                started=started,
            )

        entry = self._lock_file.tools.get(tool_name)
        if entry is None:
            strict = self._lock_file.policy.strict_pinning
            return self._finalize(
                trace_id=request.trace_id,
                case_id=request.case_id,
                action="DENY" if strict else "HOLD_FOR_HITL",
                reason_code=(
                    "MCP_UNREGISTERED_TOOL" if strict else "MCP_UNREGISTERED_TOOL_HOLD"
                ),
                message=f"Tool '{tool_name}' is not registered in MCP lock file.",
                metadata={
                    "tool_name": tool_name,
                    "observed_schema_hash": observed_canonical_hash,
                },
                tool_envelope=None,
                started=started,
            )

        envelope = self._build_envelope_safe(
            tool_name=tool_name,
            entry=entry,
            observed_canonical_hash=observed_canonical_hash,
            retry_attempt=request.retry_attempt,
        )

        # 按固定防御优先级短路执行：哈希合法性 -> 重试策略 -> 漂移校验 -> 参数信封
        decision = self._check_lock_entry_hashes(
            request=request,
            entry=entry,
            observed_canonical_hash=observed_canonical_hash,
            envelope=envelope,
            started=started,
        )
        if decision is not None:
            return decision

        decision = self._check_retry_policy(
            request=request,
            entry=entry,
            envelope=envelope,
            started=started,
        )
        if decision is not None:
            return decision

        decision = self._check_schema_pinning(
            request=request,
            entry=entry,
            observed_canonical_hash=observed_canonical_hash,
            observed_input_hash=observed_input_hash,
            envelope=envelope,
            started=started,
        )
        if decision is not None:
            return decision

        decision = self._check_argument_envelope(
            request=request,
            envelope=envelope,
            started=started,
        )
        if decision is not None:
            return decision

        return self._finalize(
            trace_id=request.trace_id,
            case_id=request.case_id,
            action="ALLOW",
            reason_code="MCP_ENVELOPE_VERIFIED",
            message=(
                f"Tool '{tool_name}' passed canonical hash pinning, retry policy, "
                "and runtime argument envelope verification."
            ),
            metadata={
                "tool_name": tool_name,
                "tool_version": entry.version,
                "approved_schema_hash": entry.canonical_schema_sha256,
                "observed_schema_hash": observed_canonical_hash,
                "side_effect_level": entry.side_effect_level,
            },
            tool_envelope=envelope,
            started=started,
        )

    def _finalize(
        self,
        *,
        trace_id: str,
        case_id: str | None,
        action: GuardAction,
        reason_code: str,
        message: str,
        metadata: dict[str, Any],
        tool_envelope: ToolEnvelopeRecord | None,
        started: float,
    ) -> GuardrailResult:
        """功能说明：统一记录耗时、落盘结构化审计日志并构造 GuardrailResult。"""
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if self._audit_logger is not None:
            self._audit_logger.log(
                trace_id=trace_id,
                case_id=case_id,
                component="mcp_envelope_guard",
                action=action,
                reason_code=reason_code,
                tool_envelope=tool_envelope,
                latency_ms=latency_ms,
            )
        return GuardrailResult(
            action=action,
            guard_name="mcp_envelope_guard",
            reason_code=reason_code,
            message=message,
            metadata=metadata,
        )
