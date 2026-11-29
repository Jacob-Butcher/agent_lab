# Agent Lab RAG 评测平台设计（evalseed + RAGAS + 管理页）

日期：2026-11-29
状态：已评审待实现
目的：在实施查询扩展/混合检索/重排之前，建立可重复基线；优化后复用同一评测集对比。

## 框架选型

| 用途 | 选用 | 说明 |
|---|---|---|
| 评测集生成 | **evalseed 0.1.1**（MIT，alpha） | 生成 single_hop / multi_hop / distractor 候选题，并做忠实性/可答性/平凡性过滤；默认连 OpenAI，通过自定义 Judge 接 DashScope |
| 评测执行 | **RAGAS 0.4.4** | faithfulness / answer relevancy / context precision / context recall；检索侧 recall/MRR/nDCG 自研（RAGAS 不提供经典 top-k 指标） |
| 前端入口 | 现有 FastAPI + 单文件页面 | 新增 `/admin/eval`，复用 `X-Admin-Token` |
| 未采用 | MiRAGE、DataMorgana | PyPI 无可用包（`mirage` 是同名无关项目，DataMorgana 不在 PyPI）；也超出 P0 范围 |

依赖放入独立的 `eval` dependency group；应用启动/测试不导入它们，评测端点按需懒加载；Docker 镜像安装该分组以便页面可用。

## 目标

- 从生产知识库拉取规范化文档 → 按页切分 → evalseed 生成候选 → **人工审核 20–30 条**形成黄金集
- 页面可完成：拉取文档、生成候选、审核保存、运行评测、查看报告
- 检索指标 + 回答质量指标（RAGAS；不可用时回退内置 LLM 评审）
- 同一评测集在优化前后可重复运行并对比

非目标：多模态/多跳跨文档生成、DataMorgana 式查询分布定制、分布式任务、CI 集成、多轮对话评测。

## 数据流

```
知识库（KBManager）→ data/eval/source/<doc_id>.md
  → 按页切分 data/eval/pages/<doc_id>__page-<NNN>.md
  → evalseed 生成候选（DashScope Judge）
  → data/eval/candidates/<job>.json
  → 页面人工审核 → data/eval/sets/<name>.json（评测集）
  → 运行评测 → data/eval/reports/<job>.json
```

## 数据布局

```
data/eval/
├── source/<doc_id>.md                 # 拉取的规范化文档（gitignored）
├── pages/<doc_id>__page-<NNN>.md      # 按页/幻灯片切分，供 evalseed 使用
├── candidates/<job_id>.json           # 生成的候选题
├── sets/<name>.json                   # 人工审核后的评测集
└── reports/<job_id>.json              # 评测报告
```

- `data/eval/` 整体 gitignore；compose 增加 `./data/eval:/app/data/eval` 挂载
- `.dockerignore` 排除 `data/eval/`，避免把评测数据打进镜像

### 新增/修改模块

| 文件 | 改动 |
|---|---|
| `src/agentlab/eval/__init__.py`（新） | 评测包入口（懒加载框架） |
| `src/agentlab/eval/storage.py`（新） | 路径、分页、候选/集合/报告 IO 与校验 |
| `src/agentlab/eval/generate.py`（新） | DashScopeJudge、evalseed Pipeline、候选转换 |
| `src/agentlab/eval/run.py`（新） | 检索指标、回答生成、RAGAS/回退评审、报告 |
| `src/agentlab/eval/jobs.py`（新） | 内存 Job 管理器（单任务锁） |
| `src/agentlab/api/eval.py`（新） | `/api/eval/*` 路由（复用 admin 鉴权） |
| `src/agentlab/kb.py` | 新增 `retrieve_full(query, top_k, threshold)` 返回完整 chunk（评测用；后续自动走混合检索） |
| `src/agentlab/main.py` | 注册 eval 路由；挂载 `/admin/eval` 页面 |
| `static/admin/eval.html`（新） | 评测管理页 |
| `static/admin/kb.html` | 增加“评测”导航链接 |
| `pyproject.toml` / `uv.lock` | 新增 `eval` dependency group |
| `Dockerfile` / `docker-compose.yml` / `.gitignore` / `.dockerignore` / `README.md` | 依赖、挂载、数据排除、文档 |

## 文档拉取与分页

- 端点 `POST /api/eval/fetch`（job）：用 `KBManager.list_docs()` / `get_doc()` 拉全部文档（无需 HTTP 回环）
- 写入 `source/<doc_id>.md`（正文）
- 分页：按 `^## (?:第\s*(\d+)\s*页|幻灯片\s*(\d+))$` 切分；无页标题则整篇作为 `page-000`（匹配时 page=0 表示“整篇文档任意页”）
- 生成页文件：`<doc_id>__page-<NNN>.md`，内容 `# <title>` + 该页正文；source 文件名即真值映射

## 评测集 schema

`sets/<name>.json`（也支持导入/导出 JSON）：

```json
{
  "name": "golden-v1",
  "created_at": "2026-11-29T...",
  "questions": [
    {"id":"q001","question":"ThreadLocal 为什么会内存泄漏？","type":"factual",
     "relevant":[{"doc_id":"pdf-b9f91f55c5","page":3}],
     "reference_answer":"...","notes":""},
    {"id":"q020","question":"...","type":"negative","relevant":[],
     "reference_answer":"知识库中未找到明确依据","notes":"库内无此内容"}
  ]
}
```

- `type`: `factual` / `semantic` / `negative` / `distractor`
- `relevant`: `doc_id` + `page`；`page=0` 表示整篇；negative/distractor 为空数组
- 名称 `^[a-z0-9][a-z0-9._-]{0,63}$`；单集最多 500 题
- 候选 schema（生成结果）额外含 `answer`、`context_preview`、`source`、`doc_id`、`page`、`qa_type`、`difficulty`、`filter_stats`

## 生成（evalseed）

1. 校验：`eval` 依赖已安装、非 mock 模式、有 DashScope Key；否则 400/503
2. 可选 `docs` 过滤：只把选中文档的 pages 复制到临时目录
3. `DashScopeJudge` 实现 evalseed `Judge` 协议：
   - 同步 `OpenAI(api_key=..., base_url=settings.dashscope_base_url)`
   - `judge()` 使用 `response_format={"type":"json_object"}`，失败时回退为纯文本解析
   - `generate()` 返回文本
   - 模型用 `settings.chat_model`；超时/重试可配
4. `Pipeline(judge=..., n_pairs=N, types=[...], seed=可选)`；`generate_from_corpus(pages_dir)`
5. 转换 `QAPair` → 候选：从 source 文件名解析 `doc_id`/`page`；`distractor` → type `distractor`、relevant 为空；保留 `filter_results` 统计
6. 保存 `candidates/<job>.json`，job 结果返回候选题与通过/拒绝统计
7. 单任务串行（全局 eval 锁）；生成较慢，页面轮询状态

## 人工审核

页面展示候选题表格：勾选、编辑问题/参考答案/页码、查看来源片段；保存为命名评测集。至少保留 20–30 条、3–5 条负例/干扰项。不提供自动“全部接受”。

## 评测（检索 + 回答）

端点 `POST /api/eval/run`（job），参数：`set`、`top_k`（1–20，默认 10）、`threshold`（可选）、`judge`（默认 true）。

### 检索指标（自研）

- 对每题调用同一检索器（`KBManager.retrieve_full()`，返回完整 chunk；基线为向量，后续自动走混合/扩展/重排）
- 页码匹配：从 chunk `heading` 解析 `第 N 页`/`幻灯片 N`；`doc_id` 精确；`page=0` 时只匹配 doc_id
- 指标：recall@1/3/5、MRR@10、nDCG@10（二值相关）、负例/干扰项误报率（返回 ≥1 条即误报）

### 回答生成

- 用与生产一致的检索结果构造上下文，直接调用 chat 模型（`SYSTEM_PROMPT` + 参考资料 + 问题），**不经过会话记忆**，保证上下文与检索指标一致
- 记录 answer 与 citations

### 回答质量（RAGAS）

- 构造 `EvaluationDataset`：`user_input`、`response`、`retrieved_contexts`（完整 chunk 内容）、`reference`
- `LangchainLLMWrapper(ChatOpenAI(...))` + `LangchainEmbeddingsWrapper(OpenAIEmbeddings(...))`（DashScope）
- 指标：`faithfulness`、`answer_relevancy`、`context_precision`、`context_recall`
- 在 `asyncio.to_thread` 中执行；RAGAS 不可用/调用失败时：
  - 记录 warning
  - 回退内置 LLM Judge：对每题输出 `correctness` 1–5、`faithfulness` 1–5（JSON），报告标注 `answer_judge: "ragas" | "fallback"`
- 负例题：reference 为“知识库中未找到明确依据”，评审检查是否编造

### 报告

`reports/<job>.json`：配置快照（top_k/threshold/judge/模型/后续检索开关）、每题明细（检索 hits、指标、answer、judge 分数）、聚合分（总体与按 type）。页面展示指标卡片与明细表，支持下载。

## 任务与 API

所有 `/api/eval/*` 复用 `X-Admin-Token`；同一时间只允许一个 eval 作业（全局锁，冲突返回 409）。

| 方法/路径 | 说明 |
|---|---|
| `GET /api/eval/status` | `{deps_installed, has_llm_key, doc_count, busy, active_job}` |
| `POST /api/eval/fetch` | 拉取文档并分页 → job |
| `POST /api/eval/generate` | `{n_pairs 5–100, types[], docs?}` → job |
| `GET /api/eval/jobs/{id}` | 状态/进度/结果/错误（内存，重启丢失；结果已落盘） |
| `GET /api/eval/sets` / `GET|PUT|DELETE /api/eval/sets/{name}` | 评测集 CRUD |
| `POST /api/eval/run` | `{set, top_k, threshold?, judge}` → job |
| `GET /api/eval/reports` / `GET /api/eval/reports/{name}` | 报告列表/详情 |

- Job 模型：`id, kind(fetch|generate|run), status(queued|running|done|error), progress(0–100 或阶段), message, result, error`
- 路径/名称全部白名单校验，禁止 `..`/绝对路径
- `deps_installed=false` 时生成/评测返回 503，页面显示安装提示

## 前端页面 `/admin/eval`

单文件 `static/admin/eval.html`（原生 JS，复用现有样式风格），从 `/admin/kb` 加导航链接：

1. **文档**：状态、已拉取文档列表、`拉取知识库文档` 按钮与进度
2. **生成候选**：n_pairs、题型多选、文档过滤、生成按钮；轮询状态；候选表格（勾选、可编辑问题/答案/页码、来源预览）
3. **保存评测集**：名称输入 → 保存；已有集合列表（查看/删除/导出）
4. **运行评测**：选择集合、top_k、阈值、回答评审开关；进度；指标卡片（recall/MRR/nDCG/误报率/RAGAS 分数）；逐题明细表；下载报告
5. **报告**：历史报告列表与查看/下载

- 所有动态内容 `textContent`；Token 存 `sessionStorage`；401 清 Token 重输；503 显示依赖未安装
- 生成/评测进行中禁用按钮，显示阶段提示

## 依赖与部署

- `pyproject.toml` 新增 `[dependency-groups] eval = ["evalseed==0.1.1", "ragas==0.4.4"]`
- 本地：`uv sync --group eval`；测试不需要该组（评测模块懒加载，测试用 fake）
- `Dockerfile` 两次 `uv sync` 均加 `--group eval`（镜像体积会增加，属预期）
- `docker-compose.yml` 挂载 `./data/eval:/app/data/eval`
- `.gitignore` / `.dockerignore` 增加 `data/eval/`
- README 增加评测使用说明（含成本提示：生成/评审会调用 LLM）

## 安全

- 仅管理员 Token 可访问；Token/Key 不落盘到仓库、不进报告/日志
- 数据目录白名单校验；jobs 单任务；报告/候选不自动提交
- 评测会消耗 DashScope 额度：页面在生成/评审前显示“将调用 LLM”的提示

## 测试（不依赖网络/框架）

- 分页与 source 映射、候选转换（含 distractor/无页文档）
- 评测集校验（名称/题数/字段/页码）
- 检索指标（recall/MRR/nDCG/负例误报）手算 fixture
- 报告聚合与配置快照
- Job 管理器（状态流转、并发 409、重启丢失但结果已落盘）
- API：鉴权、status、sets CRUD、fetch/generate/run 的 400/409/503 分支（monkeypatch 作业函数）
- 前端页面可访问、含关键控件；现有 156 个测试保持全绿，ruff 干净

## 验收

1. 页面拉取知识库文档成功，生成候选并人工审核保存 20–30 条评测集
2. 在纯向量基线运行评测，得到检索指标与 RAGAS/回退评审分，报告落盘
3. 任一步失败（无 Key、依赖缺失、作业冲突、RAGAS 异常）页面有明确提示且服务不崩溃
4. 同一评测集可重复运行；后续检索优化完成后直接对比报告
5. Token/Key 未进入 git；`data/eval/` 未进入镜像
