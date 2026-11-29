# 管理总览页与深链 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** 新增 `/admin` 运营总览页，汇总知识库与评测集统计，并支持点击深链到具体文档、评测集和报告。

**Architecture:** 新增只读汇总 API `GET /api/stats/overview`（复用 ADMIN_TOKEN）；新增单文件静态页 `static/admin/dashboard.html`；`/admin` 由 `main.py` 显式返回该页，再挂载其余静态资源。知识库页支持 `?doc=<doc_id>`，评测页支持 `?set=<name>` / `?report=<name>`，打开后自动定位。

**Tech Stack:** FastAPI、现有 evalstorage、原生 HTML/JS（textContent，无 innerHTML）。

**范围（用户已确认）**：知识库 + 评测集；卡片与列表均可点击深链；不含聊天/回答统计。

---

### Task 1: 汇总 API

**Files:**
- Create: `src/agentlab/api/stats.py`
- Modify: `src/agentlab/main.py`
- Test: `tests/test_stats_api.py`

响应结构：

```json
{
  "kb": {
    "documents": 2, "chunks": 76,
    "by_source": {"corpus": 0, "uploads": 2},
    "recent": [{"doc_id": "x", "title": "X", "chunks": 12, "source": "uploads", "updated_at": "..."}]
  },
  "eval": {
    "set_count": 1, "question_count": 25,
    "by_type": {"single_hop": 15, "multi_hop": 8, "distractor": 2},
    "sets": [{"name": "golden", "count": 25, "created_at": "..."}],
    "report_count": 3,
    "reports": [{"name": "...", "created_at": "...", "summary": {"retrieval": {}, "answer": {}, "by_type": {}}}],
    "latest": { "name": "...", "created_at": "...", "summary": {...} } | null
  },
  "services": {
    "llm_ready": true, "evalseed": true, "ragas": true,
    "busy": false, "active_job": null,
    "hybrid": true, "expansion": true, "rerank": true,
    "retrieval_mode": "hybrid+expand+rerank"
  }
}
```

- `recent` 按 `updated_at` 降序取 5 条（空值排后）。
- `by_type`：逐个 `storage.load_set` 统计；单个集合读取失败时跳过。
- 评测目录不可读/无权限：`eval` 返回 `{"error": "..."}`，知识库部分仍正常。
- `retrieval_mode`：以 `hybrid` 为基（若开关开启且非 mock），追加 `+expand`（扩展开启且 `llm_ready`）、`+rerank`（重排开启且 `llm_ready`）。

测试：
- 无 Token → 401；错误 Token → 401。
- 预置语料文档（mock + tmp 目录）与评测集、报告，断言 counts/by_type/latest。
- 页面路由 `/admin` 返回 dashboard。
- 用 monkeypatch 让 `storage.list_sets` 抛异常，断言 `eval.error` 存在且 `kb.documents` 正常。

---

### Task 2: 总览页与导航

**Files:**
- Create: `static/admin/dashboard.html`
- Modify: `src/agentlab/main.py`
- Modify: `static/admin/kb.html`、`static/admin/eval.html`
- Test: `tests/test_stats_api.py` 或 `tests/test_eval_api.py`

要求：
- 深色主题与现有两页一致；顶部 nav：总览 / 知识库 / 评测 / 问答（`/`）。
- Token 使用同一 `sessionStorage` 键 `kb_admin_token`。
- 卡片：知识库（文档/片段/内置/上传 + 最近文档列表）、评测集（数量/题量/题型分布 + 集合列表）、最新报告（核心指标 + 报告列表）、运行状态（evalseed/ragas/LLM/hybrid/expand/rerank/任务）。
- 链接：`/admin/kb?doc=<id>`、`/admin/eval?set=<name>`、`/admin/eval?report=<name>`；全部 `textContent`，禁止 `innerHTML`。
- 空状态给出下一步提示；刷新按钮。
- `main.py` 在 `/admin` 显式返回 `dashboard.html`（放在 kb/eval 路由旁，先于 StaticFiles 挂载）。
- kb/eval 页导航加「总览」。

测试：`GET /admin` 200 且包含“运营总览”、`/admin/kb?doc=` 链接文案；页面无 `innerHTML`。

---

### Task 3: 深链与文档

**Files:**
- Modify: `static/admin/kb.html`
- Modify: `static/admin/eval.html`
- Modify: `README.md`

KB：
- 首次 `loadDocs` 成功后读取 `?doc=`，调用 `openEditor(id)`，随后 `history.replaceState` 清除参数；只处理一次。

评测：
- 抽出 `loadReport(name)`；首次 `refreshStatus` 完成后处理 `?set=`（设置下拉值并滚动）与 `?report=`（加载报告并滚动到指标区）；只处理一次。

README：
- 在「知识库管理」「RAG 评测」之间加「运营总览」小节：`/admin` 展示统计、深链与 Token 复用说明。

验证：`uv run pytest -q`、`uv run ruff check .`；手动检查三个深链 URL 的页面行为。

---

## 验收

1. `/admin` 展示 KB 文档/片段、评测集题量与题型、最新报告指标、运行状态。
2. 点击文档/评测集/报告可跳到对应页面并自动打开/选中。
3. 未设 Token 或 Token 错误时页面提示输入，API 返回 401/503。
4. 评测目录异常时总览仍显示知识库统计并提示评测数据不可用。
5. 现有 `/admin/kb`、`/admin/eval` 行为不回归；全部测试通过。
