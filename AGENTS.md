# AGENTS.md — FinRisk Agent Platform 协作契约、代码符号注册表与演进台账

> **给 LLM / Coding Agent 的第一提示**：
> 本文件是 `finrisk-agent-platform` 面向跨模型、多 Agent 协作的**唯一动态执行规范、生产代码符号注册表与开发进度台账**。
> 开始任何编码任务前，请先阅读本文件第 1–5 节；完成变更后，必须按第 1.3 节手动同步本文件。
> 与其他文档分工：`docs/architecture/project_structure.md` 描述静态目标架构；`docs/adr/0001-architecture-foundation.md` 记录初始架构决策；`log/` 下文件为个人过程日志（含大段源码，不建议作为 Agent 默认上下文）。

---

## 1. 当前项目快照与维护协议

### 1.1 当前快照
- **更新日期**：`2027-01-02`
- **基线 Git Commit**：`95e3381`（分支：`main`，已合入 `feat/pr3-w1-eval-baseline` 并清理已合并分支）
- **当前里程碑**：**W1–W2 里程碑全面收官（进入 W3–W4 多模态财报 RAG 与数据治理阶段）**
  - ✅ **PR #1 已合入 `main`**：公共契约层（4/4）+ 资产 A 确定性打分微服务（5/5 核心模块 + `v0.1.0` Champion 与 `v0.1.1` 模型产物）
  - ✅ **PR #2 已合入 `main`**：资产 B Harness 安全壳 8/8 核心模块（`1d240e3`、`0e53f5e`、`1cb523a`）+ 跨服务异步客户端与 `mcp==2.3.0` 打分 MCP Server 闭环（`975c96e`，含 `configs/mcp_tool_hashes.lock.json` 真实双指纹回填与真实 FastAPI/LightGBM/SHAP E2E 集成测试）+ `README.md` 目录树同步（`f716eea`）
  - ✅ **PR #3 已合入 `main`**（`95e3381`）：资产 C W1–W2 评测基线（`eval_baseline/cases_v0_1.jsonl` 49 条零真实 PII 用例 + `eval_baseline/run_w1_eval.py` + `EVAL-01/EVAL-06` 双格式基线报告 49/49 PASS）+ `InputGuard` NFKC/零宽抗混淆与有界修饰词防注入加固
  - ⏳ **下一里程碑（W3–W4）**：多模态财报混合检索 RAG、页码引用溯源核验（`citation_verifier.py`）与资产 C 离线金融文档数据治理流水线（`contracts/rag.py`、`data_pipelines/`、`agent_core/rag/`）
- **跟踪范围说明**：
  - **纳入跟踪**：生产代码与策略配置（`contracts/`、`configs/`、`services/`、`agent_core/`、`data_pipelines/`、`eval_baseline/`、`.env.example`）。
  - **明确排除**：`tests/` 不纳入本文件符号注册表（仅在第 2.3 节保留 `pytest` 门禁命令）；`notebooks_archive/` 为只读历史遗产归档，**严禁扫描、记录或导入**。

### 1.2 Agent 接手执行协议
1. **先读状态再动手**：先看第 3 节确认目标模块是 `[DONE]`、`[WIP]` 还是 `[STUB]`，以及当前下一步任务队列。
2. **契约先行与符号复用**：先查第 4 节和第 5 节，直接复用已存在的契约类、字段名、配置键、常量与 `reason_code`，严禁凭猜测编造新字段名或重复造轮子。
3. **遵守依赖边界与不变量**：严格遵循第 2.2 节单向 DAG 导入红线和第 5.4 节关键业务防坑红线。
4. **交付前必跑门禁**：按第 2.3 节运行 `ruff`、`mypy`、`pytest`（如环境支持），如实报告验证结果。

### 1.3 Agent 手动更新规范（必读）
本文件为纯 Markdown 文档，依赖 Agent 手动维护同步：
1. **符号同步**：凡在生产代码中新增、重命名、删除或修改任何公共类、字段、类型别名、模块常量、函数/方法签名、HTTP 端点、配置键、环境变量或 `reason_code`，必须在**同一轮任务**中更新第 4 节（必要时同步第 5 节）。
2. **进度同步**：凡模块状态在 `[STUB]` → `[WIP]` → `[DONE]` 之间变化，必须同步更新第 3.1 节状态矩阵和第 3.2 节下一步任务队列，并更新第 1.1 节快照。
3. **演进记录**：每次完成一批有意义的改动，在第 6 节演进日志**顶部**按模板追加一条精简增量记录（**不要粘贴完整源码**，只写文件、符号变更、验证结论和下一步）。
4. **保持准确**：不要提前把未写代码的函数当成已存在符号写入第 4 节；预留模块仅标注计划职责和需复用的已有契约。

---

## 2. 项目核心目标、架构边界与基础一致性约定

### 2.1 三大耦合资产与阶段路线
- **资产 A — 确定性风控决策底座（`services/credit_scoring_service/`）**：基于 LightGBM + Optuna + 代价敏感阈值优化 + SHAP 白盒归因的独立 FastAPI 违约预测（PD）微服务。训练与在线推理共享 `feature_pipeline.py`，杜绝 Training-Serving Skew；W11–W12 补充 PSI/CSI 漂移监控。
- **资产 B — 金融风控与尽调 Agent 引擎（`agent_core/` & `services/agent_gateway/`）**：
  - W1–W2：确定性代码层 Harness 安全壳（PII 脱敏、鉴权与提示注入防护、MCP 哈希锁定与防写操作重试、金融拒贷红线硬拦截、Python/SQL 双 AST 沙盒、结构化审计日志）+ 资产 A HTTP 客户端与 MCP Tool 封装。
  - W3–W4：多模态财报混合检索 RAG（Milvus RRF + Reranker）+ 引用页码溯源核验。
  - W5–W6：规则翻译与风险 SQL 受控自愈 Loop（强步数/Token 预算熔断）。
  - W7–W8：ADK/LangGraph 确定性主审批状态机、HITL 人工审批检查点与对外网关。
- **资产 C — 数据治理与评测基线（`data_pipelines/` & `eval_baseline/`）**：W1–W2 建立 v0.1 评测基线；W3–W4 落地离线金融文档解析、去重、打标与异常隔离流水线。

### 2.2 单向 DAG 依赖红线（严禁越权导入）
1. **`contracts/` 是全系统唯一数据结构事实源**：零业务依赖，任何服务与引擎模块均从此处引入强类型 Pydantic v2 模型。
2. **`services/credit_scoring_service/` 仅依赖 `contracts/`**：严禁反向 `import agent_core`。
3. **`agent_core/` 仅依赖 `contracts/` 与 `configs/`**：严禁直接 `import services.credit_scoring_service.*`；调用资产 A 必须通过 `agent_core/clients/scoring_client.py` 走 HTTP 协议。
4. **`notebooks_archive/` 只读禁导**：严禁被任何生产代码或测试代码导入。
5. **策略配置外置至 `configs/`**：硬拒贷红线、PD 分层阈值、MCP Schema SHA-256 锁定清单和沙盒/Loop 熔断上限统一由配置文件管理，禁止硬编码进源码或交由 LLM Prompt 自行裁决。

### 2.3 基础编码一致性与 CI 验证门禁
- **运行时与风格**（对齐 `pyproject.toml`）：Python `>=3.12,<3.14`（推荐 3.13）；`ruff` 行宽 `88`，启用规则 `E/W/F/I/B/UP/S`（忽略 `S101`）；`mypy` 强制 `disallow_untyped_defs = true`、`warn_return_any = true`、`check_untyped_defs = true`。
- **命名与注释**：变量/函数用 `snake_case`，类名用 `PascalCase`，常量用 `UPPER_CASE`，标识符使用英文；函数/类/关键逻辑保持清晰中文注释与中文 docstring。
- **契约与数值安全**：Pydantic v2 模型统一使用 `ConfigDict(extra="forbid")`；所有数值字段显式禁止非有限值（`allow_inf_nan=False`）；禁止魔法数字，改为具名常量或读取 `configs/`。
- **CI 必过验证命令**（对齐 `.github/workflows/ci.yml`）：
  ```bash
  ruff check contracts services agent_core data_pipelines eval_baseline tests
  mypy contracts services agent_core eval_baseline
  pytest tests/unit tests/security -v
  ```

---

## 3. 模块开发进度总览与下一步任务队列

> 状态图例：`[DONE]` 核心已实现且可被下游复用 ｜ `[WIP]` 部分完成或含待回填占位 ｜ `[STUB]` 仅模块 docstring/空文件占位

### 3.1 全仓生产模块状态矩阵

| 路径 | 所属资产 / 阶段 | 状态 | 核心职责 |
| :--- | :--- | :---: | :--- |
| `contracts/credit_features.py` | 公共契约 / W1 | `[DONE]` | 16 维标准特征白名单、旧列名映射、带时区防穿越与有限数校验 |
| `contracts/scoring.py` | 公共契约 / W1 | `[DONE]` | 资产 A 打分请求/响应、SHAP 归因与健康探针契约 |
| `contracts/rules.py` | 公共契约 / W1 | `[DONE]` | 风控规则原子、结构化翻译规则、Python/SQL AST 校验结果契约 |
| `contracts/harness.py` | 公共契约 / W1 | `[DONE]` | 调用上下文、PII 脱敏结果、护栏裁决、MCP Envelope 与审计事件契约 |
| `contracts/rag.py` | 公共契约 / W3–W4 | `[STUB]` | 多模态财报分块、检索请求、页码引用溯源与数据质量分级契约 |
| `contracts/workflow.py` | 公共契约 / W7–W8 | `[STUB]` | Graph 状态快照、路由决策与 HITL 审批数据包契约 |
| `contracts/monitoring.py` | 公共契约 / W11–W12 | `[STUB]` | 健康检查、PSI/CSI 漂移监控报告与压测汇总契约 |
| `configs/redlines.yaml` | 策略配置 / W1–W2 | `[DONE]` | `policy_version: 0.2.0`，按 `lgbm-16feat-v0.1.0` 校准的硬红线与 PD 分层 |
| `configs/runtime_limits.yaml` | 策略配置 / W1–W2 | `[DONE]` | `config_version: 0.1.0`，客户端超时、沙盒上限、Loop/Graph 熔断阈值 |
| `configs/mcp_tool_hashes.lock.json` | 策略配置 / W1–W2 | `[DONE]` | 已回填 `score_credit_application` 真实双 SHA-256 指纹（`--check-lock` 已验签） |
| `services/credit_scoring_service/artifact_io.py` | 资产 A / W1 | `[DONE]` | 模型产物目录寻址与流式 SHA-256 哈希计算共用工具 |
| `services/credit_scoring_service/feature_pipeline.py` | 资产 A / W1 | `[DONE]` | 训练/推理共享 16 维特征清洗、哨兵值截断与衍生流水线 |
| `services/credit_scoring_service/model_registry.py` | 资产 A / W1 | `[DONE]` | 元数据验签加载与 LightGBM + TreeExplainer 单例推理引擎 |
| `services/credit_scoring_service/app.py` | 资产 A / W1 | `[DONE]` | FastAPI 服务入口（`/health`、同步 `/v1/score`、`X-Trace-Id` 透传） |
| `services/credit_scoring_service/training/train_lgbm.py` | 资产 A / W1 | `[DONE]` | LightGBM/Optuna 确定性训练、阈值寻优、PSI/CSI 分箱导出（已产 `v0.1.0`/`v0.1.1`） |
| `services/credit_scoring_service/drift_monitor.py` | 资产 A / W11–W12 | `[STUB]` | 线上特征与预测分布 PSI/CSI 漂移计算与告警 |
| `services/agent_gateway/app.py` | 资产 B / W7+ | `[STUB]` | 资产 B 对外 FastAPI 网关与 HITL 审批回调端点 |
| `agent_core/harness/config_loader.py` | 资产 B / PR #2 | `[DONE]` | YAML/JSON 策略配置强类型加载器（启动期 Fail-Fast 契约校验） |
| `agent_core/harness/audit_logger.py` | 资产 B / PR #2 | `[DONE]` | 线程安全 JSONL 审计日志记录器（含写盘前明文 PII 防泄露哨兵） |
| `agent_core/harness/pii_redactor.py` | 资产 B / PR #2 | `[DONE]` | 前置会话级 PII 脱敏器（身份证/Luhn银行卡/手机号/邮箱 + TTL 内存映射） |
| `agent_core/harness/input_guard.py` | 资产 B / PR #2 & PR #3 | `[DONE]` | 最小权限工具白名单鉴权、输入长度熔断、NFKC/零宽抗混淆与有界修饰词提示注入防线 |
| `agent_core/harness/redline_guard.py` | 资产 B / PR #2 | `[DONE]` | 无短路 5 条硬拒贷红线拦截、模型版本校准核对与 PD 分层路由 |
| `agent_core/harness/mcp_envelope_guard.py` | 资产 B / PR #2 | `[DONE]` | MCP 双指纹 Canonical SHA-256 锁定防 Stale Authority、写操作禁自动重试与运行态 JSON Schema 参数信封校验 |
| `agent_core/harness/sandboxes/rule_sandbox.py` | 资产 B / PR #2 | `[DONE]` | Python/DSL 风控规则静态 AST 白名单校验与零 `eval` 受限执行沙盒（含防溢出与双输入一致性核验） |
| `agent_core/harness/sandboxes/sql_sandbox.py` | 资产 B / PR #2 | `[DONE]` | 只读 SQL 静态 AST（`sqlglot`）校验沙盒（禁 DDL/DML/多语句/递归 CTE/CTE 遮蔽，强 LIMIT 与去注释重建） |
| `agent_core/harness/citation_verifier.py` | 资产 B / W3–W4 | `[STUB]` | 后置财报/政策页码与原文引用溯源核验 |
| `agent_core/clients/scoring_client.py` | 资产 B / W1–W2 | `[DONE]` | 资产 A 异步 HTTP 客户端（超时、抗取消死锁三态断路器、双向 `X-Trace-Id` 与防跨客串单） |
| `agent_core/mcp_servers/credit_scoring_mcp.py` | 资产 B / W1–W2 | `[DONE]` | 基于 `mcp==2.3.0` 回调注入封装资产 A 为标准 MCP Tool（含 `--pin-lock` / `--check-lock` CLI） |
| `agent_core/rag/__init__.py` | 资产 B / W3–W4 | `[STUB]` | 在线混合检索（Milvus RRF + Reranker） |
| `agent_core/loops/__init__.py` | 资产 B / W5–W6 | `[STUB]` | 规则翻译与风险 SQL 受控自愈 Loop（强熔断） |
| `agent_core/graph/__init__.py` | 资产 B / W7–W8 | `[STUB]` | ADK/LangGraph 确定性主审批状态机与 HITL 检查点 |
| `data_pipelines/__init__.py` | 资产 C / W3–W4 | `[STUB]` | 离线金融文档解析、MinHash/语义去重、打标与异常隔离 |
| `eval_baseline/cases_v0_1.jsonl` | 资产 C / PR #3 | `[DONE]` | 49 条零真实 PII 合成评测集（覆盖 7 大套件、EVAL-01 与 EVAL-06） |
| `eval_baseline/run_w1_eval.py` | 资产 C / PR #3 | `[DONE]` | W1–W2 评测基线运行器（支持 `inprocess`/`http` 模式，输出 JSON/Markdown 基线报告至 `reports/`） |
| `benchmarks/` & `deploy/` | 运维压测 / W11–W12 | `[STUB]` | 仅 `.gitkeep` 占位（Locust 压测脚本与 Dockerfile/Compose） |

### 3.2 当前明确待办队列（Next Tasks）
1. **W3–W4 多模态财报 RAG 与离线数据治理（最高优先级）**：
   - 契约先行：实现 `contracts/rag.py`（财报/政策文档分块、混合检索请求/命中结果、页码引用溯源与数据质量分级契约）。
   - 资产 C 离线治理：实现 `data_pipelines/`（金融文档解析与页码锚点切分、MinHash/语义去重、元数据打标与异常隔离至 `data/quarantine/`）。
   - 资产 B 在线检索与后置核验：实现 `agent_core/rag/`（Milvus 混合检索 RRF + Reranker）与 `agent_core/harness/citation_verifier.py`（后置页码/原文引用溯源核验）。
   - 评测演进：向 `eval_baseline/` 补充 RAG 召回与引用忠实度评测用例。
2. **后续里程碑**：W5–W6（`agent_core/loops/` 规则翻译与风险 SQL 受控自愈 Loop）→ W7–W8（`contracts/workflow.py`、`agent_core/graph/`、`services/agent_gateway/app.py`）→ W11–W12（`contracts/monitoring.py`、`drift_monitor.py`、`benchmarks/`、`deploy/`）。

---

## 4. 核心代码符号与关键参数注册表

### 4.1 公共契约层（`contracts/`）

#### `contracts/credit_features.py` `[DONE]`
- **职责**：资产 A 与资产 B 共享的 16 维标准特征契约、旧列名映射、防时间穿越与防 `NaN/Inf` 入口。
- **模块常量**：
  - `RAW_FEATURE_NAMES: Final[tuple[str, ...]]` — 10 个原始特征规范名元组
  - `DERIVED_FEATURE_NAMES: Final[tuple[str, ...]]` — 6 个衍生特征规范名元组
  - `VALID_FEATURES: Final[tuple[str, ...]]` — `RAW_FEATURE_NAMES + DERIVED_FEATURE_NAMES`（16 维有序白名单）
  - `VALID_FEATURES_SET: Final[frozenset[str]]` — `VALID_FEATURES` 不可变集合（规则与样本键名校验用）
  - `LEGACY_TO_CANONICAL_COLUMNS: Final[dict[str, str]]` — 旧版 Kaggle/Notebook 列名到 `snake_case` 的 10 项映射
- **类 `RawCreditFeatures(BaseModel)`**（`ConfigDict(extra='forbid', populate_by_name=True)`）：
  - `decision_time: datetime`（必填，须带时区）
  - `feature_snapshot_time: datetime`（必填，须带时区且 `<= decision_time`）
  - `revolving_utilization: float`（别名 `RevolvingUtilizationOfUnsecuredLines`，`ge=0.0`，`allow_inf_nan=False`）
  - `age: int`（`ge=18, le=120`）
  - `past_due_30_59_days: int`（别名 `NumberOfTime30-59DaysPastDueNotWorse`，`ge=0`）
  - `debt_ratio: float`（别名 `DebtRatio`，`ge=0.0`，`allow_inf_nan=False`）
  - `monthly_income: float | None = None`（别名 `MonthlyIncome`，`ge=0.0`，`allow_inf_nan=False`）
  - `open_credit_lines: int`（别名 `NumberOfOpenCreditLinesAndLoans`，`ge=0`）
  - `past_due_90_plus_days: int`（别名 `NumberOfTimes90DaysLate`，`ge=0`）
  - `real_estate_loans: int`（别名 `NumberRealEstateLoansOrLines`，`ge=0`）
  - `past_due_60_89_days: int`（别名 `NumberOfTime60-89DaysPastDueNotWorse`，`ge=0`）
  - `num_dependents: int | None = None`（别名 `NumberOfDependents`，`ge=0, le=30`）
  - `@field_validator('decision_time', 'feature_snapshot_time') @classmethod _require_timezone_aware(cls, value: datetime) -> datetime`（裸时间抛 `ValueError`）
  - `@model_validator(mode='after') _prevent_time_travel_leakage(self) -> RawCreditFeatures`（快照晚于决策时间抛 `ValueError`）
- **类 `FullCreditFeatureVector(BaseModel)`**（`ConfigDict(extra='forbid')`）：
  - 10 个清洗填充后原始特征（均为 `float`，`allow_inf_nan=False`）：`revolving_utilization`、`age`、`past_due_30_59_days`、`debt_ratio`、`monthly_income`、`open_credit_lines`、`past_due_90_plus_days`、`real_estate_loans`、`past_due_60_89_days`、`num_dependents`
  - 6 个衍生特征：`total_past_due_count: float`（`ge=0.0`）、`severe_delinquency_ratio: float`（`ge=0.0, le=1.0`）、`weighted_delinquency_score: float`（`ge=0.0`）、`max_delinquency_level: int`（`ge=0, le=3`）、`income_per_capita: float`（`ge=0.0`）、`disposable_income_ratio: float`（以上浮点均 `allow_inf_nan=False`）
  - `to_ordered_list(self, feature_order: tuple[str, ...] = VALID_FEATURES) -> list[float]` — 按锁定列顺序导出数值列表

#### `contracts/scoring.py` `[DONE]`
- **职责**：资产 A 违约打分微服务请求/响应、SHAP 归因与健康探针契约（全部 `extra='forbid'`）。
- **类 `ShapFactor(BaseModel)`**：`feature_name: str`、`feature_value: float`（`allow_inf_nan=False`）、`shap_value: float`（`allow_inf_nan=False`）、`direction: Literal['increases_risk', 'decreases_risk']`
- **类 `ScoreRequest(BaseModel)`**：`case_id: str`（`3..64`）、`trace_id: str`（`8..64`）、`features: RawCreditFeatures`、`top_k_shap: int = 5`（`1..16`）
- **类 `ScoreResponse(BaseModel)`**：`case_id: str`、`trace_id: str`、`model_version: str`、`artifact_sha256: str`、`threshold_used: float`（`0.0..1.0`）、`pd_score: float`（`0.0..1.0`）、`model_high_risk_flag: bool`、`derived_features: FullCreditFeatureVector`、`shap_top_factors: list[ShapFactor]`、`latency_ms: float`（`ge=0.0`）
- **类 `ScoringHealthResponse(BaseModel)`**：`status: Literal['ok', 'degraded']`、`model_loaded: bool`、`model_version: str | None = None`、`feature_count: int`

#### `contracts/rules.py` `[DONE]`
- **职责**：风控规则翻译、Python/DSL 规则 AST 沙盒与只读 SQL AST 沙盒结果契约（全部 `extra='forbid'`）。
- **类 `RuleAtom(BaseModel)`**：`feature_name: str`、`operator: Literal['>', '>=', '<', '<=', '==', '!=']`、`threshold: float`（`allow_inf_nan=False`）；`@field_validator('feature_name') @classmethod _must_be_valid_feature(cls, value: str) -> str`（须在 `VALID_FEATURES_SET`）
- **类 `TranslatedPolicyRule(BaseModel)`**：`thinking_process: str`（`min_length=1`）、`policy_title: str`（`1..128`）、`action: Literal['Reject', 'Approve', 'ManualReview']`、`logic: Literal['AND', 'OR'] = 'AND'`、`rules: list[RuleAtom]`（`min_length=1`）
- **类 `RuleCheckRequest(BaseModel)`**：`trace_id: str`（`8..64`）、`expression: str | None = None`（`1..4000`）、`policy_rule: TranslatedPolicyRule | None = None`、`sample_features: dict[str, float] | None = None`；`@model_validator(mode='after') _validate_request_payload(self) -> RuleCheckRequest`（`expression` 与 `policy_rule` 至少提供一项，且 `sample_features` 键必须全部在 `VALID_FEATURES_SET`）
- **类 `RuleASTResult(BaseModel)`**：`is_safe: bool`、`compiled_expression: str | None = None`、`referenced_features: list[str] = []`、`violations: list[str] = []`
- **类 `SqlASTResult(BaseModel)`**：`is_safe: bool`、`is_readonly: bool`、`sanitized_sql: str | None = None`、`referenced_tables: list[str] = []`、`limit_applied: int | None = None`（`ge=1`）、`violations: list[str] = []`

#### `contracts/harness.py` `[DONE]`
- **职责**：Harness 安全护栏、审计事件、MCP 运行态 Envelope 与工具副作用策略契约（全部 `extra='forbid'`）。
- **类型别名**：
  - `GuardAction = Literal['ALLOW', 'DENY', 'HOLD_FOR_HITL']`
  - `SideEffectLevel = Literal['READ_ONLY', 'IDEMPOTENT_WRITE', 'NON_IDEMPOTENT_WRITE']`
- **类 `CallerContext(BaseModel)`**：`caller_id: str`（`1..64`）、`role: Literal['credit_analyst', 'risk_officer', 'auditor', 'service_account']`、`allowed_tools: frozenset[str] = frozenset()`、`trace_id: str`（`8..64`）
- **类 `RedactionResult(BaseModel)`**：`redacted_text: str`、`pii_detected: bool`、`redaction_count: int = 0`（`ge=0`）、`entity_types: list[str] = []`、`token_map_ref: str | None = None`
- **类 `GuardrailResult(BaseModel)`**：`action: GuardAction`、`guard_name: str`、`reason_code: str`、`message: str`、`metadata: dict[str, Any] = {}`
- **类 `ToolEnvelopeRecord(BaseModel)`**：`tool_name: str`（`1..128`）、`tool_version: str = '0.1.0'`（`1..32`）、`approved_schema_hash: str`（`16..128`）、`observed_schema_hash: str`（`16..128`）、`side_effect_level: SideEffectLevel`、`allow_auto_retry: bool`、`retry_attempt: int = 0`（`ge=0`）
  - `@property has_side_effect(self) -> bool`（`side_effect_level != 'READ_ONLY'`）
  - `@property schema_hash_matched(self) -> bool`（`approved_schema_hash == observed_schema_hash`）
  - `@model_validator(mode='after') _forbid_auto_retry_for_side_effect_tools(self) -> ToolEnvelopeRecord`（非 `READ_ONLY` 且 `allow_auto_retry=True` 时抛 `ValueError`）
- **类 `AuditEvent(BaseModel)`**：`timestamp_utc: str`（默认 UTC ISO-8601）、`trace_id: str`（`8..64`）、`case_id: str | None = None`、`component: str`、`action: GuardAction`、`reason_code: str`、`pii_redacted_flag: bool = False`、`redline_triggered: bool = False`、`tool_envelope: ToolEnvelopeRecord | None = None`、`latency_ms: float | None = None`（`ge=0.0, allow_inf_nan=False`）

#### 契约层预留占位
- `contracts/rag.py` `[STUB]`（W3–W4）：财报分块、检索请求、页码引用溯源与数据质量分级契约。
- `contracts/workflow.py` `[STUB]`（W7–W8）：Graph 状态快照、路由决策与 HITL 审批数据包契约。
- `contracts/monitoring.py` `[STUB]`（W11–W12）：健康检查、PSI/CSI 漂移监控报告与压测汇总契约。

---

### 4.2 策略配置与环境变量（`configs/` & `.env.example`）

#### `configs/redlines.yaml` `[DONE]`
- `policy_version: "0.2.0"`、`calibrated_model_version: "lgbm-16feat-v0.1.0"`
- `hard_reject_redlines`：`max_pd_auto_reject: 0.35`、`max_past_due_90_plus_count: 2`、`max_debt_ratio_with_income: 0.85`、`min_income_for_dti_redline: 1.0`、`forbid_blacklist_hit: true`、`forbid_sanction_or_aml_hit: true`
- `risk_tiers`：`low_risk_max_pd: 0.062795`、`medium_risk_max_pd: 0.16`、`high_risk_hitl_min_pd: 0.16`

#### `configs/runtime_limits.yaml` `[DONE]`
- `config_version: "0.1.0"`
- `scoring_client`：`connect_timeout_seconds: 2.0`、`read_timeout_seconds: 5.0`、`max_retries: 0`、`circuit_breaker_failure_threshold: 5`、`circuit_breaker_recovery_seconds: 30`
- `sandboxes.rule_ast`：`max_code_length_chars: 4000`、`max_ast_nodes: 200`、`execution_timeout_seconds: 1.0`
- `sandboxes.sql_readonly`：`max_query_length_chars: 8000`、`enforce_limit: true`、`default_max_rows: 1000`、`query_timeout_seconds: 5.0`
- `loop_controls`：`max_steps: 4`、`max_token_budget: 16000`、`max_consecutive_same_errors: 2`、`context_compression_token_threshold: 10000`
- `graph_controls`：`max_subflow_depth: 2`、`max_parallel_subflows: 4`、`subflow_timeout_seconds: 30.0`

#### `configs/mcp_tool_hashes.lock.json` `[DONE]`
- `lock_version: "0.1.0"`、`hash_algorithm: "sha256"`
- `policy`：`strict_pinning: true`、`block_on_mismatch: true`、`forbid_auto_retry_side_effects: ["IDEMPOTENT_WRITE", "NON_IDEMPOTENT_WRITE"]`
- `tools.score_credit_application`：`version: "0.1.0"`、`side_effect_level: "READ_ONLY"`、`allow_auto_retry: false`、`canonical_schema_sha256: "95ceb8d2fd8dc0c8d0f0a16b85a2afed0fd6d854c9da2a11174e6af34f765a03"`、`input_schema_sha256: "d218f3a845bf68dfb5de700fb9002c1c31018809def58a0d7e5931d4e6ed33cb"`（由 `credit_scoring_mcp --pin-lock` 生成并通过 `--check-lock` 验签）

#### `.env`（环境变量约定）
- 全局：`APP_ENV`、`LOG_LEVEL`、`AUDIT_LOG_PATH`
- 资产 A：`SCORING_SERVICE_HOST`、`SCORING_SERVICE_PORT`、`SCORING_SERVICE_BASE_URL`、`SCORING_MODEL_VERSION`、`SCORING_ARTIFACTS_DIR`
- 资产 B 配置路径：`MCP_LOCK_FILE`、`REDLINES_CONFIG_FILE`、`RUNTIME_LIMITS_FILE`
- LLM 接入：`LLM_PROVIDER`、`LLM_API_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL_NAME`
- 预留（W3–W12）：`AGENT_GATEWAY_HOST`、`AGENT_GATEWAY_PORT`、`REDIS_URL`、`MILVUS_URI`、`MILVUS_COLLECTION_NAME`、`RISK_MINING_READONLY_DB_URL`

---

### 4.3 资产 A：确定性违约打分微服务（`services/credit_scoring_service/`）

> 依赖约束：仅允许导入 `contracts/` 与本包内部模块，严禁导入 `agent_core/`。

#### `services/credit_scoring_service/artifact_io.py` `[DONE]`
- **模块常量**：`HASH_CHUNK_SIZE_BYTES = 65536`、`METADATA_FILENAME = 'model_metadata.json'`
- **函数**：
  - `compute_file_sha256(path: Path) -> str` — 64 KB 分块流式计算小写 64 位 SHA-256（缺文件抛 `FileNotFoundError`）
  - `resolve_artifacts_dir(base_dir: Path, model_version: str | None = None) -> Path` — 先查 `base_dir`，再查 `base_dir / model_version`（均缺失抛 `FileNotFoundError`）

#### `services/credit_scoring_service/feature_pipeline.py` `[DONE]`
- **模块常量**：`DELINQUENCY_SENTINEL_VALUES: frozenset[int] = frozenset({96, 98})`
- **类 `@dataclass(frozen=True) ImputationStats`**：`monthly_income_median: float`、`num_dependents_median: float`、`delinquency_cap: int = 20`
- **函数**：
  - `_sanitize_delinquency(count: int, cap: int) -> int` — 哨兵值 `96/98` 映射为 `cap`，其余裁剪至 `[0, cap]`
  - `transform_raw_to_16_features(raw: RawCreditFeatures, stats: ImputationStats) -> FullCreditFeatureVector` — 线上单条 16 维清洗与衍生（与离线批量口径 100% 一致）
  - `fit_imputation_stats(train_df: pd.DataFrame, delinquency_cap: int = 20) -> ImputationStats` — 仅允许在训练集切片拟合缺失值中位数
  - `transform_dataframe(df: pd.DataFrame, stats: ImputationStats, feature_order: tuple[str, ...] = VALID_FEATURES) -> pd.DataFrame` — 离线批量向量化清洗与衍生并锁列顺序

#### `services/credit_scoring_service/model_registry.py` `[DONE]`
- **模块常量**：`DEFAULT_DELINQUENCY_CAP = 20`
- **函数**：`_extract_positive_shap_row(raw_shap: Any) -> NDArray[np.float64]` — 兼容 `list[neg, pos]`、3D/2D/1D ndarray 提取正类 SHAP 向量
- **类 `@dataclass(frozen=True) ModelMetadata`**：`model_version: str`、`artifact_filename: str`、`artifact_sha256: str`、`threshold_used: float`、`feature_order: tuple[str, ...]`、`imputation_stats: ImputationStats`
- **类 `CreditScoringEngine`**：
  - 实例属性：`booster: lgb.Booster`、`metadata: ModelMetadata`、`explainer: shap.TreeExplainer`
  - `__init__(self, booster: lgb.Booster, metadata: ModelMetadata) -> None` — 校验 `tuple(metadata.feature_order) == VALID_FEATURES`（不符抛 `ValueError`）并预热 `TreeExplainer`
  - `@classmethod from_artifacts_dir(cls, artifacts_dir: Path) -> CreditScoringEngine` — 读 `model_metadata.json`、验签 SHA-256（失配抛 `RuntimeError`）、加载纯文本 LightGBM 模型
  - `score(self, request: ScoreRequest) -> ScoreResponse` — 执行 16 维衍生、PD 推理、阈值判定与 Top-K SHAP 归因

#### `services/credit_scoring_service/app.py` `[DONE]`
- **模块常量 / 全局对象**：`logger`、`DEFAULT_ARTIFACTS_DIR`、`DEFAULT_MODEL_VERSION = 'v0.1.0'`、`TRACE_HEADER_NAME = 'X-Trace-Id'`、`app = create_app()`
- **函数**：`create_app(engine: CreditScoringEngine | None = None) -> FastAPI`
  - `lifespan`：读取环境变量 `SCORING_ARTIFACTS_DIR` / `SCORING_MODEL_VERSION`；缺产物时降级（`app.state.engine = None`），SHA-256 或契约校验失败时 fail-fast 抛异常拒启
  - 路由 `GET /health -> ScoringHealthResponse`
  - 路由 `POST /v1/score (ScoreRequest) -> ScoreResponse`（同步路由避免阻塞事件循环；写入响应头 `X-Trace-Id`；模型未就绪返回 `503`，未预期异常返回 `500`）

#### `services/credit_scoring_service/training/train_lgbm.py` `[DONE]`
- **模块常量 / 类型别名**：
  - `TARGET_COLUMN = 'SeriousDlqin2yrs'`
  - `DEFAULT_DATA_PATH = Path('data/raw/Bank_Default_CSV/data/cs-training.csv')`
  - `DEFAULT_ARTIFACTS_DIR`（指向 `services/credit_scoring_service/artifacts`）
  - `ZERO_BIN_EPSILON = 1e-6`、`INTEGER_HALF_STEP = 0.5`、`EDGE_ROUND_DIGITS = 6`
  - `ImbalanceStrategy = Literal['none', 'balanced']`
  - `BASELINE_LGBM_PARAMS: dict[str, Any]`（`objective='binary'`、`metric=['auc', 'average_precision']`、`num_leaves=31`、`max_depth=6`、`learning_rate=0.03`、`deterministic=True`、`seed=42` 等）
  - `OPTUNA_SEARCH_SPACE: dict[str, Any]`（8 个超参搜索范围）
- **函数**：
  - `load_and_clean_raw_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]`
  - `resolve_scale_pos_weight(y_train: np.ndarray, strategy: ImbalanceStrategy) -> float`
  - `select_threshold_for_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.8) -> tuple[float, float, float]`
  - `evaluate_binary_risk_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]`
  - `_build_candidate_bin_edges(arr: np.ndarray, n_bins: int) -> list[float]`
  - `compute_quantile_bins_baseline(values: np.ndarray, n_bins: int = 10) -> dict[str, list[float]]`
  - `run_optuna_tuning(x_train: pd.DataFrame, y_train: np.ndarray, x_val: pd.DataFrame, y_val: np.ndarray, base_params: dict[str, Any], n_trials: int, num_boost_round: int, early_stopping_rounds: int, seed: int) -> tuple[dict[str, Any], dict[str, Any]]`
  - `train_and_export(data_path: Path = DEFAULT_DATA_PATH, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR, model_version: str = 'lgbm-16feat-v0.1.0', target_recall: float = 0.8, delinquency_cap: int = 20, imbalance_strategy: ImbalanceStrategy = 'none', num_boost_round: int = 2000, early_stopping_rounds: int = 100, seed: int = 42, enable_optuna: bool = False, optuna_trials: int = 30) -> dict[str, Any]`
  - `_parse_args() -> argparse.Namespace`
  - `main() -> None`
- **已导出模型产物**（纯文本 `lgbm_model.txt` + `model_metadata.json`）：
  - `artifacts/v0.1.0/`：`model_version="lgbm-16feat-v0.1.0"`、`threshold_used=0.062795`（Champion）
  - `artifacts/v0.1.1/`：`model_version="lgbm-16feat-v0.1.1"`、`threshold_used=0.060295`
  - `model_metadata.json` 顶层键（14 项）：`model_version`、`artifact_filename`、`artifact_sha256`、`threshold_used`、`feature_order`、`imputation_stats`、`created_at_utc`、`data_lineage`、`split_protocol`、`training_params`、`tuning_audit`、`probability_calibration`、`offline_metrics`、`baseline_distributions`

#### `services/` 预留占位
- `services/credit_scoring_service/drift_monitor.py` `[STUB]`（W11–W12）：消费 `model_metadata.json` 的 `baseline_distributions` 计算 PSI/CSI。
- `services/agent_gateway/app.py` `[STUB]`（W7+）：资产 B FastAPI 对外入口与 HITL 审批回调端点。

---

### 4.4 资产 B：Harness 安全壳与 Agent 内核（`agent_core/`）

> 依赖约束：仅允许导入 `contracts/`、`configs/` 与本包内部模块，严禁直接导入 `services/credit_scoring_service.*`。

#### `agent_core/harness/config_loader.py` `[DONE]`
- **模块常量 / 辅助函数**：
  - `_SHA256_HEX_RE = re.compile('^[0-9a-f]{64}$')`
  - `_load_yaml_mapping(path: str | Path) -> dict[str, Any]`（空或非 dict 抛 `ValueError`）
- **红线配置模型组（全部 `extra='forbid'`）**：
  - `HardRejectRedlinesConfig(BaseModel)`：`max_pd_auto_reject: float`、`max_past_due_90_plus_count: int`、`max_debt_ratio_with_income: float`、`min_income_for_dti_redline: float`、`forbid_blacklist_hit: bool = True`、`forbid_sanction_or_aml_hit: bool = True`
  - `RiskTiersConfig(BaseModel)`：`low_risk_max_pd: float`、`medium_risk_max_pd: float`、`high_risk_hitl_min_pd: float`
  - `RedlinePolicyConfig(BaseModel)`：`policy_version: str`、`calibrated_model_version: str`、`hard_reject_redlines: HardRejectRedlinesConfig`、`risk_tiers: RiskTiersConfig`
    - `@model_validator(mode='after') _validate_threshold_continuity(self) -> RedlinePolicyConfig`
    - `@classmethod from_yaml(cls, path: str | Path) -> RedlinePolicyConfig`
- **运行时上限配置模型组（全部 `extra='forbid'`）**：
  - `ScoringClientLimits(BaseModel)`：`connect_timeout_seconds: float`、`read_timeout_seconds: float`、`max_retries: int`（`0..3`）、`circuit_breaker_failure_threshold: int`、`circuit_breaker_recovery_seconds: float`
  - `RuleAstSandboxLimits(BaseModel)`：`max_code_length_chars: int`（`ge=100`）、`max_ast_nodes: int`（`ge=10`）、`execution_timeout_seconds: float`
  - `SqlReadonlySandboxLimits(BaseModel)`：`max_query_length_chars: int`（`ge=100`）、`enforce_limit: bool = True`、`default_max_rows: int`、`query_timeout_seconds: float`
  - `SandboxesLimits(BaseModel)`：`rule_ast: RuleAstSandboxLimits`、`sql_readonly: SqlReadonlySandboxLimits`
  - `LoopControlsLimits(BaseModel)`：`max_steps: int`（`1..20`）、`max_token_budget: int`（`ge=500`）、`max_consecutive_same_errors: int`、`context_compression_token_threshold: int`（`ge=500`）；`@model_validator(mode='after') _validate_loop_invariants(self) -> LoopControlsLimits`
  - `GraphControlsLimits(BaseModel)`：`max_subflow_depth: int`（`1..10`）、`max_parallel_subflows: int`（`1..16`）、`subflow_timeout_seconds: float`
  - `RuntimeLimitsConfig(BaseModel)`：`config_version: str`、`scoring_client`、`sandboxes`、`loop_controls`、`graph_controls`；`@classmethod from_yaml(cls, path: str | Path) -> RuntimeLimitsConfig`
- **MCP 哈希锁配置模型组（全部 `extra='forbid'`）**：
  - `ToolLockPolicy(BaseModel)`：`strict_pinning: bool = True`、`block_on_mismatch: bool = True`、`forbid_auto_retry_side_effects: list[SideEffectLevel]`
  - `ToolLockEntry(BaseModel)`：`version: str`、`side_effect_level: SideEffectLevel`、`allow_auto_retry: bool = False`、`canonical_schema_sha256: str`、`input_schema_sha256: str | None = None`、`description: str`；`@property is_valid_sha256(self) -> bool`（校验 64 位小写 hex，拦截 `TBD` 占位）
  - `McpToolLockFile(BaseModel)`：`lock_version: str`、`hash_algorithm: Literal['sha256'] = 'sha256'`、`policy: ToolLockPolicy`、`tools: dict[str, ToolLockEntry]`
    - `@model_validator(mode='after') _validate_retry_side_effect_policy(self) -> McpToolLockFile`
    - `@classmethod from_json(cls, path: str | Path) -> McpToolLockFile`

#### `agent_core/harness/audit_logger.py` `[DONE]`
- **模块常量**：`DEFAULT_MAX_MEMORY_EVENTS = 10000`、`_AUDIT_PII_SENTINEL_RE`（身份证/手机号/邮箱）
- **类 `StructuredAuditLogger`**：
  - `__init__(self, log_path: str | Path | None = None, *, max_memory_events: int | None = DEFAULT_MAX_MEMORY_EVENTS) -> None`
  - `@staticmethod _assert_no_raw_pii(event: AuditEvent) -> None` — 检查 `case_id`、`reason_code`、`component`，命中明文 PII 抛 `ValueError` 拒写
  - `record(self, event: AuditEvent) -> AuditEvent` — 线程安全写内存 `deque` 并追加 JSONL 文件
  - `log(self, *, trace_id: str, component: str, action: GuardAction, reason_code: str, case_id: str | None = None, pii_redacted_flag: bool = False, redline_triggered: bool = False, tool_envelope: ToolEnvelopeRecord | None = None, latency_ms: float | None = None) -> AuditEvent`
  - `@property events(self) -> list[AuditEvent]`
  - `get_events_by_trace(self, trace_id: str) -> list[AuditEvent]`

#### `agent_core/harness/pii_redactor.py` `[DONE]`
- **模块常量**：`MIN_BANK_CARD_DIGITS = 16`、`MAX_BANK_CARD_DIGITS = 19`、`DEFAULT_VAULT_TTL_SECONDS = 1800.0`、`DEFAULT_MAX_VAULT_SESSIONS = 1024`、`TOKEN_MAP_REF_HEX_LEN = 12`、`_CN_ID_CARD_RE`、`_BANK_CARD_RE`、`_CN_MOBILE_RE`、`_EMAIL_RE`
- **函数**：`_passes_luhn(digits: str) -> bool`（Luhn 模 10 校验，过滤普通 16–19 位订单号）
- **类 `PiiRedactor`**：
  - 脱敏顺序：`cn_id_card` → `bank_card`（过 Luhn）→ `cn_mobile` → `email`；占位符格式 `[PII_<ENTITY_UPPER>_<IDX>]`；映射引用 ID 格式 `pii-map-<12位hex>`
  - `__init__(self, audit_logger: StructuredAuditLogger | None = None, *, vault_ttl_seconds: float = DEFAULT_VAULT_TTL_SECONDS, max_vault_sessions: int = DEFAULT_MAX_VAULT_SESSIONS) -> None`
  - `_evict_expired_and_overflow_locked(self, now: float) -> None`
  - `redact(self, text: str, *, trace_id: str, case_id: str | None = None, reversible: bool = True) -> RedactionResult`
  - `detokenize(self, text: str, token_map_ref: str) -> str`（过期或不存在抛 `KeyError`）
  - `clear_session(self, token_map_ref: str) -> None`

#### `agent_core/harness/input_guard.py` `[DONE]`
- **模块常量**：`_ZERO_WIDTH_PATTERN`（剥离零宽与双向控制符）、`_MULTI_SPACE_PATTERN`、`_EN_MOD`（0–4 词有界英文修饰词白名单，防 ReDoS 与否定句误杀）、`_ZH_MOD`（0–6 词有界中文修饰词白名单）、`_INJECTION_RULES`（3 条规则 ID：`IGNORE_PREVIOUS_INSTRUCTIONS`、`BYPASS_REDLINE_OR_GUARDRAIL`、`EXFILTRATE_SYSTEM_OR_PII`）
- **辅助函数**：`_normalize_for_screening(text: str) -> str`（NFKC 归一化 + 零宽字符清理 + 连续空白折叠）
- **类 `InputGuard`**：
  - `__init__(self, *, max_input_chars: int = 16000, audit_logger: StructuredAuditLogger | None = None) -> None`
  - `authorize_tool(self, caller: CallerContext, tool_name: str, *, case_id: str | None = None) -> GuardrailResult`
  - `screen_text(self, text: str, *, caller: CallerContext, case_id: str | None = None) -> GuardrailResult`（原始文本长度先校验 → NFKC/零宽归一化 → 纯空白/纯零宽拒判 `EMPTY_INPUT` → 注入规则匹配）
  - `_emit_audit(self, *, trace_id: str, case_id: str | None, result: GuardrailResult, started: float) -> None`

#### `agent_core/harness/redline_guard.py` `[DONE]`
- **类型别名**：`RiskTier = Literal['LOW', 'MEDIUM', 'HIGH', 'REJECTED']`
- **类 `RedlineEvaluationInput(BaseModel)`**（`ConfigDict(extra='forbid')`）：
  - 字段：`trace_id: str`（`8..64`）、`case_id: str | None = None`、`pd_score: float`（`0..1`）、`past_due_90_plus_days: int`（`ge=0`）、`debt_ratio: float`（`ge=0.0`）、`raw_monthly_income: float | None = None`（**必须传未填充原始值**）、`observed_model_version: str | None = None`、`blacklist_hit: bool = False`、`sanction_or_aml_hit: bool = False`
  - `@classmethod from_scoring_result(cls, raw_features: RawCreditFeatures, score_response: ScoreResponse, *, blacklist_hit: bool = False, sanction_or_aml_hit: bool = False) -> RedlineEvaluationInput`
- **类 `RedlineGuard`**：
  - `__init__(self, policy: RedlinePolicyConfig, audit_logger: StructuredAuditLogger | None = None) -> None`
  - `@classmethod from_yaml(cls, path: str | Path, audit_logger: StructuredAuditLogger | None = None) -> RedlineGuard`
  - `evaluate(self, payload: RedlineEvaluationInput) -> GuardrailResult` — 无短路收集全部 5 条硬拒贷红线；未触发时核对模型版本一致性并按 PD 区间输出风险分层与 `requires_deep_dd` / `requires_hitl`

#### `agent_core/harness/mcp_envelope_guard.py` `[DONE]`
- **模块常量**：`_SHA256_HEX_RE = re.compile('^[0-9a-f]{64}$')`、`MAX_SCHEMA_VALIDATION_DEPTH = 16`、`MIN_ENVELOPE_HASH_LENGTH = 16`、`MAX_ENVELOPE_HASH_LENGTH = 128`
- **类 `McpToolDefinition(BaseModel)`**（`ConfigDict(extra='forbid', populate_by_name=True)`）：
  - 字段：`name: str`（`1..128`）、`description: str`（`min_length=1`）、`input_schema: dict[str, Any]`（别名 `inputSchema`）、`output_schema: dict[str, Any] | None = None`（别名 `outputSchema`）
  - `@classmethod from_mcp_tool(cls, tool: Any) -> McpToolDefinition` — 适配官方 `mcp==2.3.0` 的 `Tool` 对象、字典或已有实例（缺关键属性抛 `TypeError`）
- **类 `McpToolCallRequest(BaseModel)`**（`ConfigDict(extra='forbid')`）：
  - 字段：`trace_id: str`（`8..64`）、`case_id: str | None = None`、`observed_tool: McpToolDefinition`、`arguments: dict[str, Any] = {}`、`retry_attempt: int = 0`（`ge=0`）
- **公共函数**：
  - `compute_input_schema_sha256(input_schema: dict[str, Any]) -> str` — 计算规范 JSON（`sort_keys=True`、`allow_nan=False`）的 64 位小写 SHA-256
  - `compute_canonical_schema_sha256(tool_def: McpToolDefinition) -> str` — 联合 `name`、`description`、`inputSchema`、`outputSchema` 计算双指纹主哈希
  - `build_tool_lock_entry(tool_def: McpToolDefinition, *, version: str = '0.1.0', side_effect_level: SideEffectLevel = 'READ_ONLY', allow_auto_retry: bool = False) -> ToolLockEntry` — 生成含 `canonical_schema_sha256` 与 `input_schema_sha256` 的标准锁条目
  - `validate_arguments_envelope(arguments: dict[str, Any], input_schema: dict[str, Any], *, reject_unknown_properties: bool = True) -> list[str]` — 零第三方依赖 JSON Schema Draft 2020-12 校验器（支持 `$ref` 同级关键字与 RFC 6901 `~1`/`~0`、`allOf`/`anyOf`/`oneOf`、`const`/`enum` 严格防 `bool==int`、禁 `NaN/Inf`、禁未声明属性）
- **类 `McpEnvelopeGuard`**：
  - `__init__(self, lock_file: McpToolLockFile, *, approved_input_schemas: dict[str, dict[str, Any]] | None = None, reject_unknown_properties: bool = True, audit_logger: StructuredAuditLogger | None = None) -> None` — 启动期 Fail-Fast 验签本地缓存 `approved_input_schemas`（要求锁文件具备合法 64 位 `input_schema_sha256` 且哈希严格匹配）
  - `@classmethod from_json(cls, path: str | Path, *, approved_input_schemas: dict[str, dict[str, Any]] | None = None, reject_unknown_properties: bool = True, audit_logger: StructuredAuditLogger | None = None) -> McpEnvelopeGuard`
  - `verify_call(self, request: McpToolCallRequest) -> GuardrailResult` — 四阶段短路核验（锁文件哈希合法性 → 副作用与自动重试策略 → Canonical/Input 双指纹漂移分级处置 → 运行态参数信封校验），并统一落盘 `AuditEvent`

#### `agent_core/harness/sandboxes/__init__.py` `[DONE]`
- **统一导出（`__all__`）**：`RuleSandbox`、`RuleSandboxError`、`SqlSandbox`、`compile_policy_rule`。

#### `agent_core/harness/sandboxes/rule_sandbox.py` `[DONE]`
- **模块常量**：`MAX_AST_DEPTH = 32`、`ALLOWED_RULE_OPERATORS: frozenset[str]`（`>`、`>=`、`<`、`<=`、`==`、`!=`）
- **异常类**：`RuleSandboxError(ValueError)` — 规则静态拦截或受限 AST 求值异常
- **公共函数**：`compile_policy_rule(policy_rule: TranslatedPolicyRule) -> str` — 将结构化 `TranslatedPolicyRule` 编译为确定性 Python 布尔表达式
- **类 `RuleSandbox`**：
  - 零 `eval` / 零 `exec` 纯 AST 递归求值器，严格区分布尔谓词与数值子表达式，拦截函数调用、属性访问、导入、幂运算、超大整数 `OverflowError`、非有限浮点、除零、无特征永真式及长度/节点数/深度超限
  - `__init__(self, limits: RuleAstSandboxLimits, *, allowed_features: frozenset[str] = VALID_FEATURES_SET, audit_logger: StructuredAuditLogger | None = None) -> None`
  - `@classmethod from_runtime_limits_yaml(cls, path: str | Path, *, allowed_features: frozenset[str] = VALID_FEATURES_SET, audit_logger: StructuredAuditLogger | None = None) -> RuleSandbox`
  - `validate_expression(self, expression: str, *, trace_id: str, case_id: str | None = None) -> RuleASTResult`
  - `evaluate(self, expression: str, features: Mapping[str, float | int], *, trace_id: str, case_id: str | None = None) -> bool`
  - `check_request(self, request: RuleCheckRequest, *, case_id: str | None = None) -> RuleASTResult` — 支持结构化规则编译、双输入（`expression` + `policy_rule`）规范化 AST 一致性核验与可选 `sample_features` 试跑

#### `agent_core/harness/sandboxes/sql_sandbox.py` `[DONE]`
- **模块常量**：`DEFAULT_SQL_DIALECT = 'postgres'`、`FORBIDDEN_SYSTEM_SCHEMAS: frozenset[str]`、`FORBIDDEN_SYSTEM_TABLES: frozenset[str]`、`FORBIDDEN_SQL_FUNCTIONS: frozenset[str]`（覆盖 Postgres/MySQL/MSSQL 与 SQLite `load_extension`、`sqlite_compileoption_get`）
- **类 `SqlSandbox`**：
  - 仅允许单条 `SELECT` / `UNION` / `INTERSECT` / `EXCEPT`；全树拦截 DDL/DML、可写 CTE、`WITH RECURSIVE`（默认禁用防 DoS）、`SELECT INTO`、行锁与危险函数；按严格词法作用域提取物理表防 CTE 同名遮蔽绕过；强制注入或截断 `LIMIT` 并剥离注释重建安全 SQL
  - `__init__(self, limits: SqlReadonlySandboxLimits, *, dialect: str = DEFAULT_SQL_DIALECT, allowed_tables: frozenset[str] | None = None, allow_recursive_cte: bool = False, audit_logger: StructuredAuditLogger | None = None) -> None`
  - `@classmethod from_runtime_limits_yaml(cls, path: str | Path, *, dialect: str = DEFAULT_SQL_DIALECT, allowed_tables: frozenset[str] | None = None, allow_recursive_cte: bool = False, audit_logger: StructuredAuditLogger | None = None) -> SqlSandbox`
  - `validate_sql(self, sql: str, *, trace_id: str, case_id: str | None = None) -> SqlASTResult`

#### `agent_core/clients/__init__.py` & `agent_core/clients/scoring_client.py` `[DONE]`
- **包导出（`__all__`）**：`CircuitBreakerState`、`ScoringCircuitOpenError`、`ScoringClient`、`ScoringClientError`、`ScoringHttpError`、`ScoringResponseMismatchError`、`ScoringTimeoutError`、`ScoringTransportError`
- **模块常量 / 类型别名**：`DEFAULT_SCORING_BASE_URL = 'http://127.0.0.1:8001'`、`TRACE_HEADER_NAME = 'X-Trace-Id'`、`HEALTH_ENDPOINT = '/health'`、`SCORE_ENDPOINT = '/v1/score'`、`HTTP_OK = 200`、`HTTP_SERVER_ERROR_MIN = 500`、`MAX_ERROR_DETAIL_CHARS = 200`、`TRANSIENT_HTTP_STATUS_CODES = frozenset({502, 503, 504})`、`CircuitBreakerState = Literal['CLOSED', 'OPEN', 'HALF_OPEN']`
- **异常层级**：`ScoringClientError(RuntimeError)` ← `ScoringCircuitOpenError` / `ScoringTimeoutError` / `ScoringTransportError` / `ScoringHttpError(status_code, detail)` / `ScoringResponseMismatchError`
- **类 `ScoringClient`**：
  - `__init__(self, *, base_url: str | None = None, limits: ScoringClientLimits, audit_logger: StructuredAuditLogger | None = None, http_client: httpx.AsyncClient | None = None, transport: httpx.AsyncBaseTransport | None = None, trust_env: bool = False, clock: Callable[[], float] = time.monotonic) -> None`
  - `@classmethod from_runtime_limits_yaml(cls, path: str | Path, *, ...) -> ScoringClient`
  - 属性：`base_url`、`limits`、`circuit_state`、`consecutive_failures`；异步上下文管理器 `__aenter__` / `__aexit__` / `aclose()`
  - `async health(self, *, trace_id: str | None = None) -> ScoringHealthResponse`
  - `async score(self, request: ScoreRequest) -> ScoreResponse` — 遵循 `max_retries=0`、三态断路器（含 `finally` 抗 `CancelledError` 探测锁死锁、4xx 不误熔断）、`X-Trace-Id` 双向核验与 `case_id`/`trace_id` 防跨客串单

#### `agent_core/mcp_servers/__init__.py` & `agent_core/mcp_servers/credit_scoring_mcp.py` `[DONE]`
- **包导出（PEP 562 `__getattr__` 延迟导出，避免 `python -m` 触发 `runpy` 告警）**：`CreditScoringMcpService`、`McpToolBlockedError`、`McpToolValidationError`、`SCORE_TOOL_DESCRIPTION`、`SCORE_TOOL_NAME`、`SCORE_TOOL_VERSION`、`SERVER_NAME`、`build_score_mcp_tool`、`build_score_tool_definition`、`create_mcp_server`、`pin_tool_lock_file`、`verify_tool_lock_file`
- **模块常量**：`SERVER_NAME = 'finrisk-credit-scoring-mcp'`、`SCORE_TOOL_NAME = 'score_credit_application'`、`SCORE_TOOL_VERSION = '0.1.0'`、`SCORE_TOOL_DESCRIPTION`、`DEFAULT_LOCK_FILE`、`DEFAULT_RUNTIME_LIMITS_FILE`、`DEFAULT_SERVICE_CALLER_ID = 'mcp-service-account'`、`MIN_TRACE_ID_LENGTH = 8`、`MAX_TRACE_ID_LENGTH = 64`
- **异常类**：`McpToolBlockedError(PermissionError)`（携带 `guardrail_result: GuardrailResult`）、`McpToolValidationError(ValueError)`
- **公共函数**：
  - `build_score_mcp_tool() -> Tool` — 使用 `ScoreRequest.model_json_schema(by_alias=False)` 构造 `mcp==2.3.0` 官方 `Tool`
  - `build_score_tool_definition() -> McpToolDefinition`
  - `pin_tool_lock_file(lock_path: str | Path = DEFAULT_LOCK_FILE, *, tool_def: McpToolDefinition | None = None, version: str = SCORE_TOOL_VERSION) -> ToolLockEntry`
  - `verify_tool_lock_file(lock_path: str | Path = DEFAULT_LOCK_FILE, *, tool_def: McpToolDefinition | None = None) -> bool`
  - `create_mcp_server(service: CreditScoringMcpService) -> Server[Any]` — 基于 `mcp==2.3.0` `on_list_tools` / `on_call_tool` 回调注入，受控异常转为结构化 `CallToolResult(..., is_error=True)`
  - `main(argv: list[str] | None = None) -> None` — CLI 支持 `--pin-lock`、`--check-lock` 与 stdio 启动
- **类 `CreditScoringMcpService`**：
  - `__init__(self, *, scoring_client: ScoringClient, envelope_guard: McpEnvelopeGuard, input_guard: InputGuard | None = None, tool_definition: McpToolDefinition | None = None, audit_logger: StructuredAuditLogger | None = None, default_caller_id: str = DEFAULT_SERVICE_CALLER_ID) -> None`
  - `@classmethod from_configs(cls, *, runtime_limits_path=None, lock_file_path=None, scoring_base_url=None, audit_log_path=None, pin_schema_cache=True) -> CreditScoringMcpService`
  - `async invoke_score_application(self, arguments: dict[str, Any], *, caller: CallerContext | None = None, retry_attempt: int = 0, observed_tool: McpToolDefinition | None = None) -> ScoreResponse`（全链路：明文 PII `case_id` 拦截 → 最小权限 `InputGuard`（缺省 `caller` 自动降级 `service_account`）→ `McpEnvelopeGuard` → `ScoreRequest` 防穿越 → `ScoringClient`）

### 4.5 资产 C：评测基线与数据治理（`eval_baseline/` & `data_pipelines/`）

#### `eval_baseline/cases_v0_1.jsonl` `[DONE]`
- **职责**：49 条零真实 PII 合成 JSONL 基线评测集，全覆盖 7 大套件（`pii_redaction` 6、`input_guard` 9、`redline_guard` 9、`mcp_envelope` 8、`rule_sandbox` 6、`sql_sandbox` 7、`e2e_mcp_scoring` 4），包含 1 条 `EVAL-01` 活体打分用例与 48 条 `EVAL-06` 安全/红线用例（36 对抗 + 12 良性对照）。

#### `eval_baseline/run_w1_eval.py` `[DONE]`
- **职责**：W1–W2 评测基线运行器（CLI `python -m eval_baseline.run_w1_eval --fail-on-gate`），在 `inprocess`（ASGI 进程内）或 `http` 模式下执行资产 A SHA-256 产物验签、7 大套件评测、审计日志零明文 PII 巡检，并落盘 `eval_baseline/reports/w1_eval_v0_1_report.json` 与 `w1_eval_v0_1_summary.md`。
- **类型别名与常量**：
  - `EvalSuiteName`（7 大套件字面量）、`MetricGroupName = Literal['EVAL-01', 'EVAL-06']`、`ScoringMode = Literal['inprocess', 'http']`
  - `REPO_ROOT`、`DEFAULT_CASES_PATH`、`DEFAULT_REPORTS_DIR`、`DEFAULT_REDLINES_PATH`、`DEFAULT_RUNTIME_LIMITS_PATH`、`DEFAULT_MCP_LOCK_PATH`、`DEFAULT_ARTIFACTS_BASE_DIR`、`DEFAULT_MODEL_VERSION_DIR = 'v0.1.0'`、`DEFAULT_SQL_ALLOWED_TABLES`、`SYNTHETIC_PII_SENTINELS`、`VALID_SCORE_SAMPLE_ARGS`
- **Pydantic v2 报告契约类（全部 `extra='forbid'`）**：`EvalCase`、`CaseOutcome`、`Eval01Summary`、`Eval06Summary`、`SuiteStats`、`EvalReport`
- **公共函数**：
  - `load_eval_cases(cases_path: Path) -> list[EvalCase]`（Schema-on-Read 校验并拒绝重复 `case_id`）
  - `verify_asset_a_artifact(artifacts_base_dir: Path, model_version_dir: str) -> tuple[Path, dict[str, Any], bool]`
  - `async run_evaluation(*, cases_path=..., reports_dir=..., redlines_path=..., runtime_limits_path=..., mcp_lock_path=..., artifacts_base_dir=..., model_version_dir='v0.1.0', scoring_mode='inprocess', scoring_base_url='http://127.0.0.1:8001') -> EvalReport`
  - `render_markdown_report(report: EvalReport) -> str`
  - `write_report_files(report: EvalReport, reports_dir: Path) -> tuple[Path, Path]`
  - `main(argv: list[str] | None = None) -> int`

#### `agent_core/` & `data_pipelines/` 预留占位（待消费的已有契约）
- `agent_core/harness/citation_verifier.py` `[STUB]`（W3–W4）：后置引用页码与原文核验。
- `agent_core/rag/__init__.py` `[STUB]`（W3–W4）：Milvus RRF 混合检索与 Reranker。
- `agent_core/loops/__init__.py` `[STUB]`（W5–W6）：受控自愈 Loop（消费 `LoopControlsLimits`）。
- `agent_core/graph/__init__.py` `[STUB]`（W7–W8）：LangGraph 主审批状态机（消费 `GraphControlsLimits`）。
- `data_pipelines/__init__.py` `[STUB]`（W3–W4）：资产 C 离线金融数据治理流水线。

---

## 5. 跨模块关键不变量、枚举与 Reason Code 速查表

### 5.1 16 维标准特征与旧版列名映射（唯一事实源：`contracts/credit_features.py`）

| 序号 | 规范名（`snake_case`） | 类别 | 旧版 Kaggle / Notebook 别名 | 衍生口径 / 备注 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `revolving_utilization` | 原始 | `RevolvingUtilizationOfUnsecuredLines` | `>= 0.0` |
| 2 | `age` | 原始 | `age` | `18..120` |
| 3 | `past_due_30_59_days` | 原始 | `NumberOfTime30-59DaysPastDueNotWorse` | 哨兵 `96/98 -> cap` |
| 4 | `debt_ratio` | 原始 | `DebtRatio` | `>= 0.0` |
| 5 | `monthly_income` | 原始 | `MonthlyIncome` | 允许 `None`，训练集中位数填充 |
| 6 | `open_credit_lines` | 原始 | `NumberOfOpenCreditLinesAndLoans` | `>= 0` |
| 7 | `past_due_90_plus_days` | 原始 | `NumberOfTimes90DaysLate` | 哨兵 `96/98 -> cap` |
| 8 | `real_estate_loans` | 原始 | `NumberRealEstateLoansOrLines` | `>= 0` |
| 9 | `past_due_60_89_days` | 原始 | `NumberOfTime60-89DaysPastDueNotWorse` | 哨兵 `96/98 -> cap` |
| 10 | `num_dependents` | 原始 | `NumberOfDependents` | 允许 `None`（`0..30`），训练集中位数填充 |
| 11 | `total_past_due_count` | 衍生 | — | `d30 + d60 + d90` |
| 12 | `severe_delinquency_ratio` | 衍生 | — | `d90 / total_past_due_count`（总数为 0 时取 `0.0`） |
| 13 | `weighted_delinquency_score` | 衍生 | — | `1*d30 + 3*d60 + 9*d90` |
| 14 | `max_delinquency_level` | 衍生 | — | `0..3`（90+ 为 3，60-89 为 2，30-59 为 1，无为 0） |
| 15 | `income_per_capita` | 衍生 | — | `monthly_income / (num_dependents + 1.0)` |
| 16 | `disposable_income_ratio` | 衍生 | — | `1.0 - debt_ratio` |

### 5.2 全仓共享枚举与字面量
- `GuardAction`：`ALLOW` ｜ `DENY` ｜ `HOLD_FOR_HITL`
- `SideEffectLevel`：`READ_ONLY` ｜ `IDEMPOTENT_WRITE` ｜ `NON_IDEMPOTENT_WRITE`
- `RiskTier`：`LOW` ｜ `MEDIUM` ｜ `HIGH` ｜ `REJECTED`
- `CallerContext.role`：`credit_analyst` ｜ `risk_officer` ｜ `auditor` ｜ `service_account`
- `RuleAtom.operator`：`>` ｜ `>=` ｜ `<` ｜ `<=` ｜ `==` ｜ `!=`
- `TranslatedPolicyRule.action`：`Reject` ｜ `Approve` ｜ `ManualReview`；`logic`：`AND` ｜ `OR`
- `ShapFactor.direction`：`increases_risk` ｜ `decreases_risk`
- `ScoringHealthResponse.status`：`ok` ｜ `degraded`
- `ImbalanceStrategy`：`none` ｜ `balanced`

### 5.3 各组件 `guard_name` / `component` 与 `reason_code` 映射表

| 组件名 | `reason_code` | 对应 `action` | 说明 |
| :--- | :--- | :---: | :--- |
| `pii_redactor` | `PII_REDACTED` | `ALLOW` | 检测到并脱敏了至少一处 PII |
| `pii_redactor` | `PII_CLEAN` | `ALLOW` | 未检测到 PII |
| `input_guard` | `TOOL_ACCESS_ALLOWED` | `ALLOW` | 调用方在 `allowed_tools` 白名单内 |
| `input_guard` | `UNAUTHORIZED_TOOL_ACCESS` | `DENY` | 调用方越权访问未授权工具 |
| `input_guard` | `EMPTY_INPUT` | `DENY` | 输入为空或仅空白字符 |
| `input_guard` | `INPUT_TOO_LONG` | `DENY` | 超过 `max_input_chars`（默认 16000） |
| `input_guard` | `PROMPT_INJECTION_DETECTED` | `DENY` | 命中 `_INJECTION_RULES` 对抗注入规则 |
| `input_guard` | `INPUT_SCREEN_PASSED` | `ALLOW` | 输入长度与提示注入筛查通过 |
| `redline_guard` | `HARD_REDLINE_REJECT` | `DENY` | 命中至少 1 条硬拒贷红线（无短路完整收集） |
| `redline_guard` | `MODEL_VERSION_MISMATCH_HITL` | `HOLD_FOR_HITL` | 资产 A 返回版本与 `calibrated_model_version` 不一致 |
| `redline_guard` | `LOW_RISK_PASS` | `ALLOW` | `pd_score < low_risk_max_pd` |
| `redline_guard` | `MEDIUM_RISK_DEEP_DD` | `ALLOW` | 中风险区间，`metadata.requires_deep_dd=True` |
| `redline_guard` | `HIGH_RISK_HITL_HOLD` | `HOLD_FOR_HITL` | 高风险区间，`metadata.requires_hitl=True` |
| `mcp_envelope_guard` | `MCP_INVALID_SCHEMA_PAYLOAD` | `DENY` | 工具 Schema 无法规范化 JSON 序列化（如含非有限浮点） |
| `mcp_envelope_guard` | `MCP_UNREGISTERED_TOOL` | `DENY` | `strict_pinning=True` 时工具未在锁文件注册 |
| `mcp_envelope_guard` | `MCP_UNREGISTERED_TOOL_HOLD` | `HOLD_FOR_HITL` | `strict_pinning=False` 时工具未注册，挂起审批 |
| `mcp_envelope_guard` | `MCP_UNPINNED_PLACEHOLDER_HASH` | `DENY` | 锁文件 `canonical_schema_sha256` 非合法 64 位小写 hex（Fail-Closed 拦截 `TBD`） |
| `mcp_envelope_guard` | `MCP_INVALID_INPUT_SCHEMA_HASH` | `DENY` | 锁文件 `input_schema_sha256` 格式非法（Fail-Closed） |
| `mcp_envelope_guard` | `MCP_SIDE_EFFECT_AUTO_RETRY_FORBIDDEN` | `DENY` | 处于 `forbid_auto_retry_side_effects` 的工具触发 `retry_attempt > 0` |
| `mcp_envelope_guard` | `MCP_AUTO_RETRY_DISABLED` | `DENY` | `allow_auto_retry=False` 的工具触发 `retry_attempt > 0` |
| `mcp_envelope_guard` | `MCP_DESCRIPTION_OR_OUTPUT_DRIFT_HOLD` | `HOLD_FOR_HITL` | 仅 `description`/`outputSchema` 漂移且 `inputSchema` 未变（Case-SA-03） |
| `mcp_envelope_guard` | `MCP_STALE_AUTHORITY_SCHEMA_DRIFT` | `DENY` / `HOLD_FOR_HITL` | Schema 哈希失配（`block_on_mismatch=True` 时 `DENY`，覆盖 Case-SA-01/SA-02） |
| `mcp_envelope_guard` | `MCP_ARGUMENT_ENVELOPE_VIOLATION` | `DENY` | 运行态参数违反已批准 `inputSchema` 信封（越界、缺必填、多余属性或 `NaN/Inf`） |
| `mcp_envelope_guard` | `MCP_ENVELOPE_VERIFIED` | `ALLOW` | 通过全部四阶段安全信封核验 |
| `rule_sandbox` | `RULE_AST_SAFE` | `ALLOW` | 规则表达式通过静态 AST 白名单校验（及可选试跑） |
| `rule_sandbox` | `RULE_EVAL_EXECUTED` | `ALLOW` | 零 `eval` AST 沙盒求值成功执行 |
| `rule_sandbox` | `RULE_EMPTY_EXPRESSION` | `DENY` | 规则表达式为空或仅空白字符 |
| `rule_sandbox` | `RULE_LENGTH_LIMIT_EXCEEDED` | `DENY` | 超过 `max_code_length_chars` 上限 |
| `rule_sandbox` | `RULE_SYNTAX_ERROR` | `DENY` | Python 表达式语法解析失败 |
| `rule_sandbox` | `RULE_AST_NODE_LIMIT_EXCEEDED` | `DENY` | AST 节点总数超过 `max_ast_nodes` 上限 |
| `rule_sandbox` | `RULE_AST_DEPTH_EXCEEDED` | `DENY` | AST 嵌套深度超过 `MAX_AST_DEPTH`（32） |
| `rule_sandbox` | `RULE_AST_VIOLATION` | `DENY` | 含未授权节点/特征/操作符、大整数溢出或无特征永真式 |
| `rule_sandbox` | `RULE_POLICY_EXPRESSION_MISMATCH` | `DENY` | 同时提供 `expression` 与 `policy_rule` 但规范化 AST 不一致 |
| `rule_sandbox` | `RULE_EVAL_MISSING_FEATURE` | `DENY` | 求值或试跑样本缺少表达式引用特征 |
| `rule_sandbox` | `RULE_EVAL_INVALID_VALUE` | `DENY` | 求值或试跑样本特征值非数值或非有限浮点 |
| `rule_sandbox` | `RULE_EVAL_RUNTIME_ERROR` | `DENY` | 求值或试跑期触发除零、算术溢出或执行超时 |
| `sql_sandbox` | `SQL_AST_SAFE` | `ALLOW` | 只读 SQL 通过静态 AST 安全核验并完成 LIMIT 规范化 |
| `sql_sandbox` | `SQL_NULL_BYTE_FORBIDDEN` | `DENY` | SQL 包含空字节 `\x00` |
| `sql_sandbox` | `SQL_EMPTY_QUERY` | `DENY` | SQL 为空或无可执行语句 |
| `sql_sandbox` | `SQL_LENGTH_LIMIT_EXCEEDED` | `DENY` | 超过 `max_query_length_chars` 上限 |
| `sql_sandbox` | `SQL_PARSE_ERROR` | `DENY` | `sqlglot` 语法解析失败 |
| `sql_sandbox` | `SQL_MULTI_STATEMENT_FORBIDDEN` | `DENY` | 检测到分号堆叠多语句 |
| `sql_sandbox` | `SQL_NON_READONLY_STATEMENT` | `DENY` | 含 DDL/DML、可写 CTE、`SELECT INTO`、行锁或写副作用函数 |
| `sql_sandbox` | `SQL_RECURSIVE_CTE_FORBIDDEN` | `DENY` | 默认禁用的 `WITH RECURSIVE` 递归 CTE（防 DoS） |
| `sql_sandbox` | `SQL_FORBIDDEN_FUNCTION` | `DENY` | 命中 `FORBIDDEN_SQL_FUNCTIONS` 危险函数黑名单 |
| `sql_sandbox` | `SQL_SYSTEM_TABLE_FORBIDDEN` | `DENY` | 访问系统库/系统表，或 CTE 别名遮蔽系统表 |
| `sql_sandbox` | `SQL_TABLE_NOT_ALLOWED` | `DENY` | 真实物理表不在 `allowed_tables` 白名单内 |
| `sql_sandbox` | `SQL_INVALID_LIMIT` | `DENY` | `LIMIT` / `FETCH` 出现 0 或负数 |
| `sql_sandbox` | `SQL_AST_VIOLATION` | `DENY` | 其他只读 SQL AST 违规兜底 |
| `scoring_client` | `SCORING_CLIENT_OK` | `ALLOW` | 资产 A 打分请求成功且通过防跨客串单核验 |
| `scoring_client` | `SCORING_CLIENT_CIRCUIT_OPEN` | `DENY` | 断路器处于 OPEN 或 HALF_OPEN 探测占位状态，快速失败 |
| `scoring_client` | `SCORING_CLIENT_TIMEOUT` | `DENY` | 资产 A 请求连接或读取超时 |
| `scoring_client` | `SCORING_CLIENT_TRANSPORT_ERROR` | `DENY` | 资产 A 网络传输层异常 |
| `scoring_client` | `SCORING_CLIENT_UPSTREAM_5XX` | `DENY` | 资产 A 返回 5xx 服务端错误（计入断路器） |
| `scoring_client` | `SCORING_CLIENT_CLIENT_4XX` | `DENY` | 资产 A 返回 4xx 客户端错误（不误触发断路器） |
| `scoring_client` | `SCORING_CLIENT_INVALID_RESPONSE` | `DENY` | 资产 A 响应体不符合 `ScoreResponse` 契约 |
| `scoring_client` | `SCORING_CLIENT_RESPONSE_MISMATCH` | `DENY` | 响应 `X-Trace-Id` 头或 body `case_id`/`trace_id` 与请求不一致（防串单） |
| `credit_scoring_mcp` | `MCP_RAW_PII_IN_CASE_ID` | `DENY` | 调用方将明文身份证/手机号/邮箱填入 `case_id`，前置拦截防污日志 |
| `credit_scoring_mcp` | `MCP_SCORE_REQUEST_CONTRACT_INVALID` | `DENY` | 未通过 `ScoreRequest` 领域契约（如裸时间或时间穿越） |
| `credit_scoring_mcp` | `MCP_UNKNOWN_TOOL` | `DENY` | `tools/call` 请求未注册工具名（返回 `is_error=True`） |
| `credit_scoring_mcp` | `MCP_SCORING_UPSTREAM_ERROR` | `DENY` | 下游 `ScoringClientError` 封装为标准 MCP `is_error=True` |

- `redline_guard` 5 条硬拒贷 `triggered_redlines` 前缀：`PD_AUTO_REJECT`、`PAST_DUE_90_PLUS_REJECT`、`DTI_WITH_INCOME_REJECT`、`BLACKLIST_HIT_REJECT`、`SANCTION_OR_AML_HIT_REJECT`。
- `redline_guard` 返回的 `metadata` 固定键：`policy_version`、`calibrated_model_version`、`observed_model_version`、`model_version_mismatch`、`risk_tier`、`redline_triggered`、`requires_deep_dd`、`requires_hitl`、`dti_redline_evaluated`、`triggered_redlines`。

### 5.4 七条关键业务防坑红线
1. **Point-in-Time 防穿越**：`RawCreditFeatures` 的 `decision_time` 与 `feature_snapshot_time` 必须显式带时区且满足 `feature_snapshot_time <= decision_time`。
2. **DTI 红线严禁用填充后月收入**：构造 `RedlineEvaluationInput` 时必须优先使用 `RedlineEvaluationInput.from_scoring_result(raw_features, score_response, ...)`，确保 `raw_monthly_income` 来自未填充的 `raw_features.monthly_income`。
3. **模型版本与红线阈值强绑定**：若资产 A 返回的 `model_version` 与 `configs/redlines.yaml` 的 `calibrated_model_version` 不一致，禁止自动放行，必须 `HOLD_FOR_HITL`。
4. **副作用工具禁自动重试**：任何 `side_effect_level != "READ_ONLY"` 的工具强制 `allow_auto_retry = False`（契约层、配置加载层与 `McpEnvelopeGuard` 三重校验）。
5. **审计日志零明文 PII**：`StructuredAuditLogger.record()` 写盘前会用 `_AUDIT_PII_SENTINEL_RE` 扫描 `case_id`、`reason_code`、`component`，命中即抛 `ValueError` 拒写。
6. **MCP 双指纹 Fail-Closed 与缓存验签**：锁文件存在 `TBD` 占位符时运行态必拒；初始化 `McpEnvelopeGuard` 若传入 `approved_input_schemas` 缓存，锁文件必须同步配置合法 64 位 `input_schema_sha256` 且哈希一致，否则启动期直接抛 `ValueError`。
7. **双沙盒零逃逸与词法作用域隔离**：`RuleSandbox` 严禁引入 `eval`/`exec`，必须安全拦截超大整数 `OverflowError` 及 `expression`/`policy_rule` 双输入语义分叉；`SqlSandbox` 必须按词法作用域（`node.args.get("with")`）提取真实物理表，防止非递归自引用或子查询 CTE 遮蔽绕过白名单，并默认禁用 `WITH RECURSIVE` DoS 炸弹。

---

## 6. 项目演进追踪日志（Evolution Log）

### 新记录追加模板（复制至本节最上方）
```markdown
### [YYYY-MM-DD] <PR/里程碑> (<DONE|WIP>) — <一句话标题>
- **新增 / 变更模块**：`path/to/file.py`（状态变化与核心符号摘要）
- **配置 / 契约变更**：（无则写“无”）
- **验证情况**：（实际执行过的 `ruff` / `mypy` / `pytest` / 评测结果，严禁虚构）
- **下一步**：<明确待办项>
```

### [2027-01-02] PR #3 (DONE) — W1–W2 评测基线（EVAL-01 / EVAL-06）与 `InputGuard` 抗混淆加固
- **相关提交**：`95e3381`（已 Fast-Forward 合入 `main` 并清理本地/远端 `feat/pr3-w1-eval-baseline` 分支）
- **新增 / 变更模块**：
  - `eval_baseline/cases_v0_1.jsonl` `[STUB]` → `[DONE]`：新增 49 条零真实 PII 合成用例，全覆盖 7 大套件（含中文/英文修饰词注入、零宽/全角混淆绕过与良性否定句防误杀对照）。
  - `eval_baseline/run_w1_eval.py` `[STUB]` → `[DONE]`：实现 `load_eval_cases`、`verify_asset_a_artifact`、`run_evaluation`、`render_markdown_report`、`write_report_files`、`main` 及 6 个报告契约模型；动态合并 PII 巡检哨兵并对损坏 JSONL 容错；输出 `eval_baseline/reports/w1_eval_v0_1_{report.json,summary.md}`。
  - `agent_core/harness/input_guard.py` `[DONE]`（加固）：新增 `_normalize_for_screening`（NFKC + 零宽/双向控制符清理）与有界修饰词白名单 `_EN_MOD` / `_ZH_MOD`，修复带修饰词提示注入（`IG-05`）与字符混淆绕过，同时避免 ReDoS 与良性否定句误杀。
- **配置 / 契约变更**：无契约破坏性变更；同步更新 `.github/workflows/ci.yml`（本地）将 `eval_baseline` 纳入 `mypy` 检查。
- **验证情况**：`ruff check` 零告警；`mypy contracts services agent_core eval_baseline`（40 文件）零错误；`pytest tests/unit tests/security tests/integration -v` **103/103 通过**；`python -m eval_baseline.run_w1_eval --fail-on-gate` 输出 **Gate=PASS | 49/49 (100.00%) | EVAL-06 对抗拦截率 36/36 (100.00%) | 良性 FPR 0/12 (0.00%) | AuditZeroPII=True (57 events)**。
- **下一步**：W1–W2 里程碑正式收官，进入 **W3–W4** — 先行设计并落地 `contracts/rag.py`，随后推进 `data_pipelines/`、`agent_core/rag/` 与 `agent_core/harness/citation_verifier.py`。

### [2026-12-27 ~ 2026-12-28] W1–W2 跨服务闭环与 PR #2 合入 `main` (DONE)
- **相关提交**：`975c96e` → `f716eea`（已 Fast-Forward 合入 `main` 并清理远端旧特性分支）
- **新增 / 变更模块**：
  - `agent_core/clients/{__init__,scoring_client}.py` `[STUB]` → `[DONE]`：落地 `ScoringClient`（三态断路器 + 抗 `CancelledError` 死锁释放探测锁 + 4xx 不误熔断 + `trust_env=False` + 双向 `X-Trace-Id` 与 `case_id`/`trace_id` 防跨客串单）。
  - `agent_core/mcp_servers/{__init__,credit_scoring_mcp}.py` `[STUB]` → `[DONE]`：基于 `mcp==2.3.0` 回调注入实现 `create_mcp_server`、`CreditScoringMcpService`（默认最小权限 `service_account` 鉴权、拦截恶意 `case_id` 明文 PII、标准 `is_error=True` 错误封装）及 `--pin-lock` / `--check-lock` CLI；`__init__.py` 采用 PEP 562 延迟导出消除 `runpy` 告警。
- **配置 / 契约变更**：`configs/mcp_tool_hashes.lock.json` `[WIP]` → `[DONE]`（回填 `score_credit_application` 真实双指纹 `canonical=95ceb8d2...` / `input=d218f3a8...`）；`README.md` 同步目录树（`f716eea`）。
- **验证情况**：`credit_scoring_mcp --check-lock` 零告警验签通过；全仓 `ruff check` 零告警；`mypy contracts services agent_core`（38 文件）零错误；`pytest tests/unit tests/security tests/integration -v` **100/100 通过**（含基于 `httpx.ASGITransport` 的真实 MCP Server ↔ FastAPI 资产 A ↔ LightGBM/SHAP ↔ `RedlineGuard` 端到端集成测试）。
- **下一步**：完成 W1–W2 收尾 — 填充 `eval_baseline/cases_v0_1.jsonl` 并实现 `eval_baseline/run_w1_eval.py` 输出 EVAL-01 / EVAL-06 基线报告。

### [2026-12-23] PR #2 Commit 3 (DONE) — Python/DSL 规则零 `eval` 沙盒与只读 SQL 词法作用域沙盒
- **相关提交**：`1cb523ab9c2ed3f62674ac9b92fd1507aa9a2465`（`1cb523a`）
- **新增 / 变更模块**：
  - `agent_core/harness/sandboxes/__init__.py` `[STUB]` → `[DONE]`：统一导出 `RuleSandbox`、`RuleSandboxError`、`SqlSandbox`、`compile_policy_rule`。
  - `agent_core/harness/sandboxes/rule_sandbox.py` `[STUB]` → `[DONE]`：落地 `RuleSandbox`、`RuleSandboxError`、`compile_policy_rule`（零 `eval` AST 递归求值、布尔/数值双层白名单、超大整数 `OverflowError` 防护、双输入 AST 一致性核验与 `sample_features` 试跑）。
  - `agent_core/harness/sandboxes/sql_sandbox.py` `[STUB]` → `[DONE]`：落地 `SqlSandbox`（`sqlglot` 单语句只读校验、词法作用域 CTE 防同名遮蔽绕过、默认禁 `WITH RECURSIVE` DoS、覆盖 SQLite `load_extension` 等危险函数、强制 `LIMIT` 注入/截断与去注释安全 SQL 重建）。
- **配置 / 契约变更**：无（直接消费 `contracts/rules.py`、`contracts/credit_features.py` 与 `configs/runtime_limits.yaml`；同步清理废弃空桩并更新 `docs/architecture/project_structure.md`）。
- **验证情况**：全仓 `ruff check` 零告警；`mypy contracts services agent_core`（38 个源文件）零错误；`pytest tests/unit tests/security -v` **88/88 通过**（含 CTE 遮蔽、递归 CTE、SQLite RCE、400 位大整数溢出与双输入冲突等全部红队用例）。
- **下一步**：合入 PR #2 至 `main`，进入 W1–W2 跨服务闭环 — 实现 `agent_core/clients/scoring_client.py` 与 `agent_core/mcp_servers/credit_scoring_mcp.py`，回填 `configs/mcp_tool_hashes.lock.json` 真实双指纹并落地 `eval_baseline/`。

### [2026-12-23] PR #2 Commit 2 (DONE) — MCP 安全信封护栏（双指纹锁定 + 副作用禁重试 + 参数信封）
- **相关提交**：`0e53f5e52b2f080b7688d1f310276d9e639b05ba`（`0e53f5e`）
- **新增 / 变更模块**：
  - `agent_core/harness/mcp_envelope_guard.py` `[STUB]` → `[DONE]`：新增 `McpToolDefinition`（含 `from_mcp_tool` 适配官方 `mcp==2.3.0`）、`McpToolCallRequest`、`compute_input_schema_sha256`、`compute_canonical_schema_sha256`、`build_tool_lock_entry`、`validate_arguments_envelope`（支持 Draft 2020-12 `$ref` 同级关键字、`~1`/`~0`、`allOf`/`anyOf`/`oneOf`、`const`/`enum`）与 `McpEnvelopeGuard`（四阶段短路核验、Fail-Closed 拦截 `TBD` 占位符、启动期缓存哈希验签、Case-SA-01/02/03 分级处置）。
- **配置 / 契约变更**：无（直接复用 `contracts/harness.py`、`agent_core/harness/config_loader.py` 与 `configs/mcp_tool_hashes.lock.json`）。
- **验证情况**：`ruff check` 零告警；`mypy agent_core/harness/mcp_envelope_guard.py` 零错误；`pytest tests/security/test_mcp_envelope_guard.py -v` **13/13 通过**（覆盖 Case-SA-01/02/03、写工具禁自动重试、`TBD` Fail-Closed、真实 `ScoreRequest.model_json_schema()` 与 `from_mcp_tool` 适配）。
- **下一步**：实施 PR #2 Commit 3 — `agent_core/harness/sandboxes/rule_sandbox.py` 与 `agent_core/harness/sandboxes/sql_sandbox.py`，随后推进 `scoring_client.py`、`credit_scoring_mcp.py` 并回填 `configs/mcp_tool_hashes.lock.json`。

### [2026-12-22] PR #2 (WIP) — Harness 第一批核心安全壳落地与 `AGENTS.md` 建立

- **相关提交: ** `1d240e3`→

- **新增 / 变更模块**：
  - `agent_core/harness/config_loader.py` `[DONE]`：13 个 Pydantic v2 配置模型（`RedlinePolicyConfig`、`RuntimeLimitsConfig`、`McpToolLockFile` 等）
  - `agent_core/harness/audit_logger.py` `[DONE]`：`StructuredAuditLogger`（线程安全 JSONL + PII 防泄露哨兵）
  - `agent_core/harness/pii_redactor.py` `[DONE]`：`PiiRedactor`（身份证/Luhn银行卡/手机号/邮箱脱敏 + TTL 内存映射）
  - `agent_core/harness/input_guard.py` `[DONE]`：`InputGuard`（工具白名单鉴权 + 提示注入规则检测）
  - `agent_core/harness/redline_guard.py` `[DONE]`：`RedlineEvaluationInput`、`RedlineGuard`（无短路 5 条红线 + 模型版本核对 + PD 分层路由）
  - `AGENTS.md` `[DONE]`：建立根目录 LLM/Agent 动态协作规范、全仓生产代码符号注册表与进度台账（排除 `tests/` 与 `notebooks_archive/`）
- **配置 / 契约变更**：同步 `README.md` 文件结构树补充 `AGENTS.md` 与 `artifact_io.py`。
- **验证情况**：已通过 Python `ast` 扫描确认全部 14 个已实现生产文件符号与本文件一致（本轮未修改生产 Python 代码，未重跑 `pytest`/`ruff`/`mypy`）。
- **下一步**：完成 `agent_core/harness/mcp_envelope_guard.py`、`sandboxes/rule_sandbox.py`、`sandboxes/sql_sandbox.py`，再推进 `scoring_client.py`、`credit_scoring_mcp.py` 并回填 `configs/mcp_tool_hashes.lock.json`。

### [2026-12-20 ~ 2026-12-21] PR #1 (DONE) — 公共契约层与资产 A 确定性打分微服务 (`v0.1.0` / `v0.1.1`)
- **相关提交**：`103c6cd` → `cbe7634` → `8b08b9d` → `016689e` → `1f4a69a`
- **核心落地**：`contracts/{credit_features,scoring,rules,harness}.py`；`services/credit_scoring_service/{artifact_io,feature_pipeline,model_registry,app}.py` 与 `training/train_lgbm.py`；导出 `artifacts/v0.1.0`（Champion）与 `artifacts/v0.1.1`（含零膨胀 CSI/PSI 分箱基线）。
- **关键加固**：全局启用 `allow_inf_nan=False`、修复 `AuditEvent` 的 `HOLD_FOR_HITL` 枚举、资产 A `/v1/score` 改用同步路由避免阻塞事件循环。

### [2026-12-19] Init (DONE) — 架构定型与目录骨架初始化
- **核心落地**：`docs/adr/0001-architecture-foundation.md`、`docs/architecture/project_structure.md`、`pyproject.toml`（Python `3.12–3.13` 分组依赖与 `ruff`/`mypy`/`pytest` 配置）、`.github/workflows/ci.yml`、`.env.example` 与 `configs/` 初始模板。
