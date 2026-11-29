# 代码模块化重构 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** 在不改变对外行为的前提下，拆分过大的核心模块、明确各模块职责，并以中文 docstring / 关键注释补齐可维护性。

**范围（用户已确认）**：核心拆分 + 中文注释为主；不拆 `rag/store.py`，不改 API 行为，不动数据库结构。

**基线**：`main` = `25a31ba`，230 测试全绿，ruff 干净。

**验收总则**：
- 现有测试**不修改、不删除**，全部通过（230）。
- 现有导入路径保持可用：`from agentlab.kb import KBManager, KbError`、`from agentlab.eval.run import ...`、`from agentlab.services import Services, build_services`。
- 仅移动/拆分代码与补注释，不改变逻辑、错误码、日志语义、接口字段。
- 每个任务结束跑全量 `uv run pytest -q` + `uv run ruff check .`。

---

## Task 1: 拆分 `kb.py` 为 `agentlab.kb` 包

**目标结构**

```
src/agentlab/kb/
  __init__.py     # 只做再导出：KBManager、KbError、DOC_ID_PATTERN
  errors.py       # KbError、DOC_ID_PATTERN
  files.py        # KbFiles：磁盘扫描/读写/源文件管理（无业务状态）
  documents.py    # DocumentService：上传/解析/保存/删除（写操作）
  manager.py      # KBManager：门面 + 列表/详情/检索
```

**职责边界**
- `KbFiles`：`corpus_dir` / `upload_dir`；`scan_dir`、`file_index`、`read`、`write_atomic`、`write_bytes_atomic`、`write_source`、`remove_source_files`、`upload_path`、`remove_stale_upload`、`iso`。
- `DocumentService`：构造参数 `(settings, store, embeddings, files, ocr, lock, on_change)`；方法 `upload` / `save_body` / `delete`；私有 `_upload_markdown` / `_upload_document` / `_embed` / `_save_index` / `_refresh_index`。写入索引成功后调用 `await self.on_change()`。
- `KBManager`：保留公开属性 `settings`、`store`、`embeddings`、`retriever`、`ocr` 与只读属性 `corpus_dir`、`upload_dir`；方法 `list_docs`、`get_doc`、`upload`、`save_body`、`delete`（委托 `DocumentService`）、`search`、`retrieve_full`、`_retrieve`。`_refresh_index` 必须在**调用时**读取 `self.retriever`（测试会赋值 `kb.retriever`），并以绑定方法传给 `DocumentService`。

**兼容要求**
- 删除 `src/agentlab/kb.py`，新建包；`__init__.py` 必须让 `from agentlab.kb import KBManager, KbError` 不变。
- `api/kb.py`、`services.py`、`main.py`、现有测试不改导入。
- `test_upload_refreshes_retriever_index`（赋值 `kb.retriever`）必须继续通过。
- 错误消息、状态码、返回字典字段保持逐字一致。

**注释**
- 每个模块顶部中文模块 docstring，说明职责与边界。
- 每个公开类/方法中文 docstring；解释原子写入、源文件清理范围（`.raw` / `.assets`）、锁的语义、写后重建索引的原因。

**测试**：现有 `tests/test_kb.py`、`tests/test_kb_formats.py`、`tests/test_kb_api.py`、`tests/test_services.py` 全部通过。

---

## Task 2: 拆分 `eval/run.py`，抽出指标/回答/评审；拆分 `services.py` 的运行时装配

**目标结构**

```
src/agentlab/eval/metrics.py   # 检索指标与有限数工具
src/agentlab/eval/answers.py   # 基于检索上下文的回答生成
src/agentlab/eval/judge.py     # RAGAS / 回退评审
src/agentlab/eval/run.py       # 仅保留 run_evaluation 编排与报告聚合
src/agentlab/bootstrap.py      # build_backends：向量库 + 会话记忆装配
src/agentlab/services.py       # Services + build_services 编排
```

**边界**
- `metrics.py`：`PAGE_RE`、`NEGATIVE_TYPES`、`page_from_heading`、`is_relevant`、`recall_at`、`mrr_at`、`ndcg_at`、`finite`、`mean`。
- `answers.py`：`EMPTY_CONTEXT_PROMPT`、`message_text`、`answer_question(chat, question, rows)`。
- `judge.py`：`fallback_judge`、`ragas_scores`、`judge_samples(settings, samples, judge_fn=None)`（由现有 `_judge_samples` 改名）；从 `answers` 导入 `message_text`，从 `metrics` 导入 `finite`。
- `run.py`：保留 `run_evaluation`，从新模块导入并在模块级再导出 `page_from_heading`、`is_relevant`、`recall_at`、`mrr_at`、`ndcg_at`，以保持 `tests/test_eval_metrics.py` 的现有导入可用。报告字段、错误处理、进度回调、NaN 清洗行为不变。
- `bootstrap.py`：`wait_for`、`pg_ping`、`build_backends(settings) -> tuple[ChunkStore, SessionMemory]`（mock / memory 分支与现有逻辑完全一致）；`services.py` 调用它，保留 `Services` 与 `build_services` 的导入路径与字段。

**附带整理**
- `rag/retriever.py` 给 `RetrievalResult` 增加 `@classmethod from_chunks(chunks, mode="vector", expanded_queries=None)`，统一生成 citations/context；`retrieve()` 与 `rag/hybrid.py::_result` 改用它（行为一致）。

**注释**
- 新模块均写中文模块 docstring 与公开方法 docstring。
- `judge.py` 注释 RAGAS 延迟导入与回退原因；`bootstrap.py` 注释 mock/内存分支与等待依赖就绪的原因。

**测试**：全部现有测试通过；`tests/test_eval_metrics.py` 的 `from agentlab.eval.run import ...` 不改。

---

## Task 3: 注释与文档补齐（行为不变）

**范围（只加注释，不改逻辑）**
- `config.py`：分组注释（模型 / 存储 / 检索 / 上传解析 / 评测 / 运行时）。
- `models.py`、`llm.py`、`memory.py`：模块 docstring 与公开类/函数 docstring。
- `rag/`：`retriever.py`、`hybrid.py`、`store.py`、`ingest.py`、`splitter.py`、`expansion.py`、`rerank.py` 的模块 docstring；对 RRF 公式、BM25 小语料 IDF 处理、停用词过滤、扩展/重排降级、增量入库哈希补充中文注释。
- `parsing/`：`base.py`、`assemble.py`、`images.py`、`pdf.py`、`docx.py`、`pptx.py`、`text.py` 的模块 docstring；对页/幻灯片标记、OCR 限额、zip-bomb 限制、编码回退补充注释。
- `api/`：`auth.py` 的常量时间比较、`chat.py` 的 SSE、`kb.py`/`eval.py`/`stats.py` 的鉴权与错误映射注释；模块 docstring。
- `graph/`：`nodes.py` 的系统提示与资料边界说明；`build.py`、`state.py` 简短 docstring。
- `eval/`：`storage.py`、`jobs.py`、`generate.py` 的模块 docstring 与关键注释（原子 JSON、单任务锁、页码切分）。
- `main.py`：路由顺序（/admin 页面先于 StaticFiles）注释。
- `README.md`：新增「代码结构」一节，列出主要包职责（api / graph / rag / parsing / eval / kb / bootstrap）。

**要求**：注释解释“为什么”，不复述代码；中文为主，技术标识符保留英文。

---

## Task 4: 全量验证与索引同步

- `uv run pytest -q`（230 passed）
- `uv run ruff check .`
- `codegraph sync .` 更新本地索引
- `git status` 干净（`.codegraph/` 仍为未跟踪本地目录）
- 最终代码审查（独立子代理）：确认行为等价、导入兼容、无循环导入、无遗漏注释、无意外 API 变更。

---

## 非目标

- 不拆 `rag/store.py`。
- 不改配置变量、接口 JSON、错误消息、数据库表。
- 不改前端页面（本轮只做 Python 侧整理）。
- 不引入新依赖。
