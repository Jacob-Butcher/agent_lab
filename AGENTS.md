# AGENTS.md

本文件面向在本仓库工作的 AI Agent 与人类贡献者，约定必要的工程要求、代码规范、提交流程与测试方式。**修改代码前先读完本文件。**

## 1. 项目概览

- Python 3.12（`>=3.12,<3.13`），使用 `uv` 管理依赖与虚拟环境。
- 技术栈：FastAPI + SSE、LangGraph、PostgreSQL/pgvector、Redis；支持 `MODEL_PROVIDER=mock` 的本地离线模式。
- 进程入口：HTTP 主应用 `agentlab.app.main:app`（容器内 8080，compose 映射 8081）。
- 目录职责见 `README.md` 的「代码结构」，新增代码放到对应包，不要堆在根目录。

## 2. 常用命令

```bash
# 安装依赖（包含 dev + eval 可选组）
uv sync --all-groups

# 本地运行（mock 模式，无需外部服务）
MODEL_PROVIDER=mock MEMORY_BACKEND=memory STORE_BACKEND=memory \
  uv run uvicorn agentlab.app.main:app --reload --port 8080

# 测试与静态检查（提交前必须全绿）
uv run pytest -q
uv run ruff check .

# Docker 部署
cp .env.example .env   # 填写配置，禁止提交 .env
docker compose up -d --build
curl -s localhost:8081/health
```

## 3. 代码规范

### 3.1 基本风格

- 行宽 100，4 空格缩进；Ruff 规则：`E, F, I, UP, B`，目标 `py312`。
- 公共函数/方法写类型注解；I/O、数据库、HTTP 优先异步实现。
- 标识符用英文；docstring 与注释用中文，并解释「为什么」而不是复述代码。
- 与周边代码保持一致的命名、结构与注释密度，不引入新的风格体系。

### 3.2 分层与依赖方向

```
api  →  app.services  →  graph / rag / kb / eval
                              ↓
                   core.llm / core.memory / app.bootstrap
        core.config / core.models / observability（横切）
```

- 低层模块（`rag/`、`graph/`、`parsing/`、`kb/`、`eval/`）不要反向导入 `api/`。
- 新的运行时依赖通过 `app/services.py` / `app/bootstrap.py` 装配，不要在路由里临时构造。
- 配置统一走 `agentlab.core.config.Settings`（pydantic-settings）：
  - 新增配置项必须同步 `.env.example` 与 `README.md` 配置表；
  - 默认值要保证本地 `mock` 模式可安全启动；
  - 禁止在代码中硬编码密钥、路径或环境相关地址。

### 3.3 依赖管理

- 直接 `import` 的包必须在 `pyproject.toml` 显式声明，不要依赖传递依赖。
- 新增/升级依赖用 `uv add` 或修改 `pyproject.toml` 后执行 `uv sync --all-groups`，并提交 `uv.lock`。
- 重依赖/可选能力（如 `ragas`、`evalseed`）放在 `eval` 依赖组，代码中用延迟导入，缺失时给出可读错误或降级。

### 3.4 错误与可观测性

- 业务错误使用 `KbError` / `ToolError` 等既有类型；不要向客户端泄露堆栈、SQL、内部路径。
- 新增外部调用（LLM、HTTP、工具）时，优先复用 `agentlab.observability` 的 `trace_attributes` / `observation` / `langfuse_callback`。
- 观测必须满足「未配置即 no-op」：没有 Langfuse/OTLP 配置或 `MODEL_PROVIDER=mock` 时行为与接入前一致，且观测层异常不得阻塞业务。

## 4. 分支与提交规范

### 4.1 分支

- 默认分支是 `main`。**非平凡改动不要直接提交到 `main`**，从 `main` 新建分支：
  - 功能：`feat/<short-topic>`
  - 修复：`fix/<short-topic>`
  - 杂项/文档：`chore/<short-topic>`、`docs/<short-topic>`
- 一个分支只做一件事，避免把无关重构混入功能提交。
- 未经用户明确要求，不要 push、不要强制推送、不要直接改 `main`。

### 4.2 Commit message

使用 Conventional Commits，英文、祈使句、冒号后小写：

```
feat: add hybrid retrieval reranking
fix: budget and merge neighbor pages instead of inflating results
chore: initialize OpenSpec spec-driven workflow
test: cover SSE error span recording
docs: document Langfuse environment variable
refactor: extract retriever factory from services
```

要求：

- 标题 ≤ 72 字符，说明「做了什么」；正文说明「为什么」与影响范围。
- 一次提交一个逻辑单元；提交后工作区应保持可运行。
- 提交前必须完成第 5 节的检查。
- 禁止提交：`.env`、密钥/Token、`data/uploads/`、`data/eval/`、`.codegraph/`、`.zcode/`、缓存与构建产物。

### 4.3 PR

- PR 目标分支为 `main`，描述包含：变更摘要、影响范围、测试证据。
- 涉及 OpenSpec change 时，链接对应 `openspec/changes/<name>/`。
- CI/本地检查未通过不要请求合并。

### 4.4 提交时机与工作区清洁

- 开始下一项复杂工作前，如果仍有未提交代码，先完成提交、推送并合并到 `main`，再开始新工作；不要跨需求累积未提交改动。
- 完成一次复杂更新后，先提交、推送并合并到 `main`，再进入下一项任务。
- 简单改动也应尽快独立提交，不要与无关改动混在同一个提交里。
- 合并完成后确认 `git status` 干净；提交与合并前按第 5 节完成检查。

## 5. 测试规范

### 5.1 基本要求

- 测试放在 `tests/test_*.py`，使用 pytest；`asyncio_mode = "auto"`，异步测试直接写 `async def`。
- 新功能必须有测试；修 bug 必须先补回归测试。
- 默认测试不得依赖网络、PostgreSQL、Redis 或外部 API。使用：
  ```python
  Settings(
      _env_file=None,
      model_provider="mock",
      memory_backend="memory",
      store_backend="memory",
      ingest_on_startup=False,
  )
  ```
- 需要真实外部服务的测试必须标记 `@pytest.mark.integration`，默认套件中应自动跳过。例如 Langfuse lite：
  ```bash
  LANGFUSE_TEST_BASE_URL=http://localhost:3000 \
    uv run pytest tests/test_langfuse_tracing.py -q
  ```

### 5.2 提交前检查

```bash
uv run ruff check .       # 必须通过
uv run pytest -q          # 必须全绿
```

- 只跑相关文件时也要在最终提交前跑一次全量 `pytest`。
- 测试失败时如实报告输出，不要为了通过而删除断言或跳过测试。

### 5.3 测试分层

| 层级 | 方式 | 要求 |
|---|---|---|
| 单元测试 | 纯函数/类，mock LLM 与内存后端 | 快、无网络 |
| API 测试 | `httpx.ASGITransport(app=...)` | 注入 `services`，必要时手动进入 lifespan |
| 集成测试 | `@pytest.mark.integration` | 需要外部服务时显式配置环境变量 |

## 6. OpenSpec 工作流

- 复杂需求先使用 `openspec:explore` 与用户沟通、澄清边界和验收标准，需求收敛后再建 change。
- 简单需求可直接实现，不强制走 OpenSpec。判断标准：
  - **复杂**：新增能力、跨模块/跨服务、涉及 API/数据模型/权限/架构，或需求存在歧义、影响范围不明确。
  - **简单**：文案/注释、明确的单点修复、配置或文档调整、不改变行为的小重构。
- 非平凡变更先建 `openspec/changes/<change-name>/`，包含 `proposal.md`、`design.md`、`specs/`、`tasks.md`。
- OpenSpec 工件使用中文；结构标题与 `SHALL/MUST` 关键字保持英文。
- 实现过程中逐项勾选 `tasks.md`；完成后运行：
  ```bash
  openspec validate <change-name>
  ```
  再按需归档。
- 实现与 spec 冲突时先更新工件并说明，不要静默缩减已承诺的行为。

## 7. 禁止事项

- 不要提交或打印任何密钥、Token、`.env` 内容。
- 不要执行破坏性数据库操作（清库、删卷）或未经确认的重写历史操作。
- 不要引入未使用的依赖或死代码；新增代码需有调用方或测试覆盖。
- 不要绕过 `ruff` / `pytest`；不要用 `--no-verify` 跳过检查。
