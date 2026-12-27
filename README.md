# FinRisk Agent Platform（金融风控与尽调一体化旗舰 Agent 平台）

## 1. 项目功能简介

**FinRisk Agent Platform** 是一个面向生产级金融信贷风控与企业尽职调查场景的一体化 AI 工程平台。系统围绕**“决策 AI 与生成式 Agent 严格解耦、主审批链路 100% 确定可审计、评测驱动开发（EDD）、零注水真实指标”**四大核心原则构建，整合三大耦合资产：

- **资产 A（确定性风控决策底座 — `services/credit_scoring_service/`）**
  - 基于 LightGBM + Optuna + 代价敏感阈值优化 + SHAP 白盒归因的独立 FastAPI 违约预测微服务。
  - 训练与推理共享特征对齐流水线与防时间穿越（Data Leakage）校验，并预留 PSI/CSI 特征与分布漂移监控接口。
- **资产 B（金融风控与尽调 Agent 引擎 — `agent_core/` & `services/agent_gateway/`）**
  - **统一 Harness 安全壳**：前置会话级 PII（身份证/银行卡/手机号）脱敏、鉴权与提示注入检测；MCP Canonical SHA-256 哈希锁定防工具定义漂移（Stale Authority）与写操作禁自动重试；Python 规则与只读 SQL 双独立 AST 沙盒；后置金融拒贷红线代码硬拦截、财报引用页码溯源核验及结构化 Trace 审计日志。
  - **演进式能力分层**：支持多模态跨页财报与制度混合检索（W3–W4）、规则翻译与风险 SQL 受控自愈 Loop（W5–W6）、ADK/LangGraph 确定性主审批状态机与 HITL 人工审批检查点（W7–W8）。
- **资产 C（金融数据治理与 Agent Eval 基线 — `data_pipelines/` & `eval_baseline/`）**
  - 覆盖多源金融文档解析清洗、MinHash/语义去重、元数据打标与异常隔离队列（W3–W4），以及涵盖检索、轨迹与结果的自动化回归评测门禁（W1–W2 v0.1 基线起步，W9–W10 迁出独立评测仓）。

---

## 2. 环境依赖

### 2.1 运行时要求

- **Python 版本**：`>= 3.12, < 3.14`（**推荐 Python 3.13**；已核验 `mcp==2.3.0`、`lightgbm`、`shap` 均支持 Python 3.13）
- **包管理工具**：推荐使用 [`uv`](https://docs.astral.sh/uv/)（也兼容标准 `pip` + `venv`）
- **操作系统**：macOS（Apple Silicon / Intel）或 Linux

> **macOS Apple Silicon 环境提示**：
> 1. 如果本机默认 `python3` 为 `3.10` 或 `3.14`，请先安装 `uv` 并使用 `uv python install 3.13` 自动管理独立的 Python 3.13 运行时（或通过 Homebrew 执行 `brew install python@3.13`）。
> 2. macOS 上运行 `lightgbm` 需要 OpenMP 运行库，请先执行：`brew install libomp`。

### 2.2 依赖分组说明（定义于 `pyproject.toml`）

项目采用**按服务分组的可选依赖**，避免确定性风控打分微服务背负大模型或向量数据库依赖：

| 依赖组 | 安装命令后缀 | 包含的核心组件 | 适用阶段 / 服务 |
| :--- | :--- | :--- | :--- |
| 核心公共层 | 默认安装 | `pydantic v2`, `pydantic-settings`, `pyyaml`, `httpx` | 全系统契约与客户端 |
| `scoring` | `.[scoring]` | `fastapi`, `uvicorn`, `lightgbm`, `shap`, `optuna`, `scikit-learn`, `pandas`, `numpy` | 资产 A 违约打分微服务 |
| `agent` | `.[agent]` | `mcp==2.3.0`, `sqlglot`, `structlog`, `redis` | 资产 B Harness 与 MCP 层 |
| `rag` | `.[rag]` | `pymilvus` | W3–W4 混合检索层 |
| `graph` | `.[graph]` | `langgraph` | W7–W8 确定性状态机 |
| `eval` | `.[eval]` | `locust` | 评测与 W11–W12 压测 |
| `dev` | `.[dev]` | `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy` | 本地开发与 CI 门禁 |

### 2.3 环境安装步骤

```bash
# 1. 进入项目根目录
cd /Users/xxxjz/Desktop/XxxJz_Project/finrisk-agent-platform

# 2. （若尚未初始化 Git）初始化本地仓库，使 .gitignore 生效
git init

# 3. 安装 uv（若本机尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 4. 创建 Python 3.13 虚拟环境并激活
uv venv --python 3.13 .venv
source .venv/bin/activate

# 5. 安装 W1-W2 完整开发依赖（资产 A + 资产 B + 评测 + 测试工具）
uv pip install -e ".[scoring,agent,eval,dev]"

# 6. 复制环境变量模板并按需填写本地配置（严禁提交 .env）
cp .env.example .env
```

---

## 3. 运行方法

> 说明：当前仓库已完成全套架构骨架与工程基建初始化，各业务模块的接口实现将按 W1–W12 里程碑逐步合入。完成对应模块编码后，使用以下命令启动与校验：

### 3.1 启动资产 A：确定性违约打分微服务（FastAPI）

```bash
source .venv/bin/activate
uvicorn services.credit_scoring_service.app:app --host 127.0.0.1 --port 8001 --reload
```

### 3.2 启动资产 B：违约打分 MCP Server

```bash
source .venv/bin/activate
python -m agent_core.mcp_servers.credit_scoring_mcp
```

### 3.3 运行资产 A 离线训练流水线（生成模型元数据与基线分布）

```bash
source .venv/bin/activate
python -m services.credit_scoring_service.training.train_lgbm
```

### 3.4 运行自动化测试与代码质量门禁（CI 必过项）

```bash
source .venv/bin/activate

# 1. 代码风格与静态安全扫描（PEP 8 / Bandit 规则）
ruff check contracts services agent_core data_pipelines eval_baseline tests

# 2. 静态类型检查
mypy contracts services agent_core

# 3. 运行确定性单元测试与安全红队测试（PII / 红线 / Stale Authority / 沙盒）
pytest tests/unit tests/security -v

# 4. 运行跨服务集成测试（需先启动资产 A 微服务或使用集成测试夹具）
pytest tests/integration -v
```

### 3.5 运行 W1–W2 v0.1 基线评测脚本（EDD 评测门禁）

```bash
source .venv/bin/activate
python -m eval_baseline.run_w1_eval
```

---

## 4. 使用说明

### 4.1 架构与编码开发规范

1. **契约先行（Contract-First）**：所有跨模块数据结构必须先在 `contracts/` 下使用 Pydantic v2 定义并加严校验（特征 Schema 启用 `extra="forbid"`），再在服务与 Agent 层引用。
2. **严守单向依赖拓扑**：
   - `services/credit_scoring_service/` 仅依赖 `contracts/`，严禁反向 `import agent_core`。
   - `agent_core/` 严禁直接 `import services/credit_scoring_service` 内部模块；调用违约模型必须通过 `agent_core/clients/scoring_client.py` 走网络协议。
   - `notebooks_archive/` 仅作历史研究归档，严禁被任何生产或测试代码导入。
3. **策略配置外置与审计**：
   - 金融拒贷红线与 PD 分层阈值统一维护在 `configs/redlines.yaml`。
   - MCP 工具的 Canonical Schema SHA-256 哈希锁与副作用策略统一维护在 `configs/mcp_tool_hashes.lock.json`。
   - 超时、沙盒资源限制、Loop 步数与 Token 预算上限统一维护在 `configs/runtime_limits.yaml`。
4. **敏感数据与合规底线**：
   - 真实 API 密钥仅通过 `.env` 注入，严禁硬编码进源码。
   - 真实金融数据统一放于受 `.gitignore` 管控的 `data/` 分层目录，严禁将未脱敏客户 PII 写入日志、测试用例或 `eval_baseline/`。
5. **评测驱动开发（EDD）**：
   - 任何护栏规则、Prompt、检索或路由逻辑修改后，必须依次通过 `ruff`、`mypy`、`pytest` 及 `eval_baseline` 回归验证，并将真实指标回填至项目台账，严禁虚构指标。

### 4.2 推荐研发推进顺序（W1–W2 起步）

1. 在 `contracts/` 实现 16 特征 Schema（含时间防穿越时间戳）、打分契约与 Harness 契约。
2. 在 `services/credit_scoring_service/` 落地 `feature_pipeline.py`、`model_registry.py` 与 `app.py`，跑通 `tests/unit/`。
3. 在 `agent_core/harness/` 落地 PII 脱敏、前置注入校验、MCP 哈希锁定防 Stale Authority、红线硬拦截、双 AST 沙盒与审计日志，跑通 `tests/security/`。
4. 在 `agent_core/clients/scoring_client.py` 与 `agent_core/mcp_servers/credit_scoring_mcp.py` 串联跨服务调用，跑通 `tests/integration/` 与 `eval_baseline/run_w1_eval.py`。

---

## 5. 文件结构说明

```text
finrisk-agent-platform/
├── README.md                                  # 项目说明文档（本文件）
├── AGENTS.md                                  # LLM/Agent 协作规范、全仓代码符号注册表与开发进度台账
├── .gitignore                                 # 金融合规级忽略规则（隔离密钥、PII、大权重、日志）
├── .env.example                               # 环境变量配置模板
├── pyproject.toml                             # 项目元数据、分组依赖与 ruff/mypy/pytest 配置
├── .github/
│   └── workflows/
│       └── ci.yml                             # CI 自动化 lint、类型检查与确定性测试门禁
├── configs/                                   # 可审计策略配置层（与代码解耦）
│   ├── mcp_tool_hashes.lock.json              # MCP Schema SHA-256 哈希锁与副作用策略清单
│   ├── redlines.yaml                          # 金融拒贷红线与风险分层阈值
│   └── runtime_limits.yaml                    # 超时、沙盒限制、Loop 步数/Token 预算熔断阈值
├── contracts/                                 # 【唯一事实来源】跨服务强类型 Pydantic v2 契约
│   ├── __init__.py
│   ├── credit_features.py                     # 16 标准特征 + 时间戳防穿越校验（extra="forbid"）
│   ├── scoring.py                             # 打分请求/响应与 SHAP 归因契约
│   ├── harness.py                             # 护栏结果、审计事件、MCP Envelope 与副作用契约
│   ├── rules.py                               # 风控规则校验与 AST 结果契约
│   ├── rag.py                                 # [W3-W4 预留] 财报分块、检索与页码溯源契约
│   ├── workflow.py                            # [W7-W8 预留] Graph 状态快照、路由与 HITL 契约
│   └── monitoring.py                          # [W11-W12 预留] 健康检查、漂移监控与压测契约
├── services/                                  # 独立微服务与对外网关层
│   ├── __init__.py
│   ├── credit_scoring_service/                # 【资产 A】确定性风控打分微服务
│   │   ├── __init__.py
│   │   ├── app.py                             # FastAPI 服务入口
│   │   ├── artifact_io.py                     # 模型产物路径解析与流式 SHA-256 校验工具
│   │   ├── feature_pipeline.py                # 训练/推理共享特征对齐与防时间穿越校验
│   │   ├── model_registry.py                  # 模型加载、元数据与代价敏感决策阈值管理
│   │   ├── drift_monitor.py                   # [W11-W12 预留] PSI/CSI 漂移监控模块
│   │   ├── training/
│   │   │   ├── __init__.py
│   │   │   └── train_lgbm.py                  # LightGBM + Optuna 可复现离线训练流水线
│   │   └── artifacts/                         # 模型元数据与基线分布（大权重由 .gitignore 排除）
│   └── agent_gateway/                         # [W7+ 预留]【资产 B】对外业务网关与 HITL 审批入口
│       ├── __init__.py
│       └── app.py
├── agent_core/                                # 【资产 B】金融风控与尽调 Agent 引擎内核
│   ├── __init__.py
│   ├── clients/                               # 跨服务异步 HTTP 客户端（解耦资产 A）
│   │   ├── __init__.py
│   │   └── scoring_client.py
│   ├── harness/                               # 确定性代码安全壳（护栏不依赖 Prompt）
│   │   ├── __init__.py
│   │   ├── pii_redactor.py                    # 前置会话级 PII 脱敏器
│   │   ├── input_guard.py                     # 前置鉴权校验与提示注入检测
│   │   ├── mcp_envelope_guard.py              # MCP 哈希锁定、运行态 Envelope 与禁副作用自动重试
│   │   ├── redline_guard.py                   # 后置金融拒贷红线硬拦截
│   │   ├── citation_verifier.py               # [W3-W4 预留] 后置财报/政策引用页码溯源核验
│   │   ├── audit_logger.py                    # 结构化 JSONL 审计日志与全链路 Trace_ID 落盘
│   │   ├── config_loader.py                   # Harness 配置文件强类型加载器（启动期 Fail-Fast 契约校验）
│   │   └── sandboxes/                         # 双语言独立安全沙盒
│   │       ├── __init__.py
│   │       ├── rule_sandbox.py                # Python/DSL 规则 AST 白名单校验与受限执行
│   │       └── sql_sandbox.py                 # 只读 SQL AST（sqlglot）安全校验
│   ├── mcp_servers/                           # MCP 工具暴露层
│   │   ├── __init__.py
│   │   └── credit_scoring_mcp.py              # 资产 A 违约打分标准 MCP Tool 封装
│   ├── rag/                                   # [W3-W4 预留] Milvus 混合检索与 Reranker
│   ├── loops/                                 # [W5-W6 预留] 规则翻译与 SQL 受控自愈 Loop
│   └── graph/                                 # [W7-W8 预留] 确定性主审批状态机与 HITL 检查点
├── data_pipelines/                            # [W3-W4 预留]【资产 C】离线金融数据治理流水线
├── data/                                      # 本地数据分层目录（raw/cleaned/quarantine，不入库）
├── eval_baseline/                             # 【资产 C 起步】W1-W2 v0.1 评测基线与报告目录
│   ├── __init__.py
│   ├── cases_v0_1.jsonl                       # 30-50 条真实风控与合规评测用例
│   ├── run_w1_eval.py                         # 一键输出 EVAL-01 / EVAL-06 基线指标
│   └── reports/                               # 评测结果输出目录
├── tests/                                     # pytest 确定性测试套件（CI 门禁）
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/                                  # 单元测试（特征流水线、打分逻辑）
│   ├── security/                              # 安全红队测试（PII、红线、注入、哈希防漂移、沙盒）
│   └── integration/                           # 跨服务联调集成测试
├── benchmarks/                                # [W11-W12 预留] Locust 并发压测脚本与报告
├── deploy/                                    # [W11-W12 预留] 非特权 Dockerfile 与部署编排
├── docs/                                      # 架构规范与决策记录
│   ├── architecture/
│   │   └── project_structure.md               # 详细目录结构与依赖边界说明
│   └── adr/
│       └── 0001-architecture-foundation.md    # 初始架构决策记录（ADR-0001）
└── notebooks_archive/                         # 历史建模实验归档（严禁被生产代码 import）
```
