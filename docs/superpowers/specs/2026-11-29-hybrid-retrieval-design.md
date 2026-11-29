# Agent Lab 检索增强（P0：查询扩展 + 混合检索 + 重排序）设计

日期：2026-11-29
状态：已实现（feat/hybrid-retrieval，2026-11-29）
前置：`2026-11-26-kb-admin-design.md`、`2026-11-26-multi-format-ingest-design.md`

## 背景与目标

当前检索是纯向量（`retriever.retrieve` → pgvector 余弦），存在两个问题：

- 短 query（如“你是”）和任意片段都有 ~0.3 相似度，召回噪声大；
- 精确术语/代码标识符（`ThreadLocal`、`G1`、异常类名）向量表达弱。

一次补齐三项 P0 优化，按顺序串成一条检索链路：

1. **查询扩展**：LLM 生成同义/相关查询（含原查询），多查询召回
2. **混合检索**：向量 + BM25（jieba 分词），RRF 融合
3. **重排序**：DashScope `gte-rerank` 对融合后的候选重排

非目标（本版不做）：

- 磁盘缓存/增量索引（后续 A3）、ParadeDB/`pg_search`、`zhparser`
- 查询/扩展结果缓存、短查询跳过检索、引用去噪
- 多进程共享 BM25 索引（当前单 worker）

## 架构

```
用户 query
  → QueryExpander（LLM，可关；mock/无 Key 时跳过）
        [q0, q1, q2]
  → 对每个 q：向量 topN（阈值）+ BM25 topN（词项命中）
  → RRF 融合（多查询 × 双路；BM25 权重可配）
  → Reranker（gte-rerank 重排前 N 条，可关；失败保留原序）
  → top_k → RetrievalResult（context + citations）
```

### 新增/修改模块

| 文件 | 改动 |
|---|---|
| `src/agentlab/rag/expansion.py`（新） | `QueryExpander` 协议、`LlmQueryExpander`、`build_expander` |
| `src/agentlab/rag/rerank.py`（新） | `Reranker` 协议、`DashScopeReranker`、`build_reranker` |
| `src/agentlab/rag/hybrid.py`（新） | `tokenize`、BM25 索引、`HybridRetriever`（编排扩展/双路/RRF/重排） |
| `src/agentlab/rag/store.py` | `ChunkStore.all_chunks() -> list[Chunk]`（协议 + InMemory + PG） |
| `src/agentlab/services.py` | 构建 expander/reranker/retriever；ingest 后 rebuild；注入 graph 与 KBManager |
| `src/agentlab/graph/nodes.py` | `make_nodes(..., retriever=None)`；retrieve 节点优先用 retriever |
| `src/agentlab/kb.py` | 构造参数新增可选 `retriever`；写后刷新索引；`search` 走 retriever；响应加 `mode`/`expanded_queries` |
| `src/agentlab/config.py` | 混合/扩展/重排配置与校验 |
| `tests/*` | 新增三块单测；更新 config/services/kb/api 相关测试 |
| `.env.example` / `README.md` | 新配置与说明 |

## 1. 查询扩展

```python
class QueryExpander(Protocol):
    async def expand(self, query: str) -> list[str]: ...
```

- `LlmQueryExpander` 用现有 chat 模型（`DashScope/Qwen`），`temperature=0`，一次调用
- Prompt：生成 N 条用于知识库检索的查询，覆盖同义词、英文缩写、相关术语；每行一条，不编号、不解释
- 结果 = `[原查询] + 去重后的变体`，最多 `1 + QUERY_EXPANSION_COUNT` 条
- 过滤：空行、过长（>200 字符）、与原查询重复；解析失败/超时/异常 → 仅保留原查询
- **mock 模式自动关闭**（`settings.is_mock`）；`QUERY_EXPANSION_ENABLED=false` 时也不调用
- 管理页检索预览把 `expanded_queries` 返回，便于观察扩展效果

## 2. 混合检索

### 分词

```python
def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = [t.strip() for t in jieba.lcut_for_search(lowered) if t.strip()]
    tokens += re.findall(r"[a-z0-9_.#$/\-]+", lowered)
    return [t for t in tokens if any(ch.isalnum() for ch in t)]
```

### 两路候选（对每个扩展查询执行）

- 向量路：`store.search(embedding, k=RAG_HYBRID_CANDIDATES, threshold=RAG_SCORE_THRESHOLD)`
- BM25 路：内存 BM25 对全部 chunk 打分，过滤 `score > 0`（至少命中一个 token），取前 `RAG_HYBRID_CANDIDATES`

### RRF 融合

所有 `（查询变体 × 检索路）` 结果视为多个有序列表，按 `(doc_id, chunk_index)` 聚合：

```python
w = settings.rag_bm25_weight          # 默认 0.4，向量权重 1-w
score += (1-w)/(60 + dense_rank)      # 每个向量列表贡献
score += w/(60 + bm25_rank)           # 每个 BM25 列表贡献
```

- 缺失某一路只累加另一路；融合分降序取候选
- 返回的 `Retrieved.score`：重排开启时为重排分，否则为 RRF 融合分
- 阈值只作用于向量路；BM25 路靠词项命中过滤

## 3. 重排序

```python
class Reranker(Protocol):
    async def rerank(self, query: str, chunks: list[Retrieved], top_k: int) -> list[Retrieved]: ...
```

- `DashScopeReranker` 调用 `RERANK_BASE_URL`（默认中国区 `gte-rerank-v2` 文本重排接口），`httpx` 异步请求，`RERANK_TIMEOUT_SECONDS` 超时
- 请求：`POST` JSON `{"model": RERANK_MODEL, "input": {"query": ..., "documents": [...]}, "parameters": {"return_documents": false, "top_n": N}}`，Header `Authorization: Bearer <DASHSCOPE_API_KEY>`
- 响应：`output.results` 中每项含 `index` 与 `relevance_score`，按分数降序重排；响应结构不符/请求失败均降级
- 候选文档文本：`f"{title} / {heading}\n{content}"`；按返回的 `relevance_score` 降序取 `top_k`
- 输入候选数 = `RERANK_CANDIDATES`（默认 20）；最终条数仍为 `RAG_TOP_K`
- **mock 模式或无 DashScope Key 自动关闭**；`RERANK_ENABLED=false` 跳过
- 失败（网络/解析/超时）→ 记录日志，保留 RRF 顺序，不影响回答

## 索引生命周期

| 时机 | 动作 |
|---|---|
| 启动：`build_services` | 构建 expander/reranker/retriever → ingest → `await retriever.rebuild()` |
| 上传/编辑/删除成功 | `KBManager` 在索引写入/删除后 `await retriever.rebuild()` |
| rebuild 失败 | 记录日志；保留旧索引（无旧索引则回退纯向量）；下次写/重启再试 |

- `rebuild` 从 `store.all_chunks()` 拉全量 chunk，分词并在 `asyncio.to_thread` 构建 `BM25Okapi`
- `asyncio.Lock` 串行化多次 rebuild；查询读取旧索引，重建成功后原子替换
- 单 worker 假设：每进程一份索引；多 worker/大规模后续上磁盘缓存或 ParadeDB

## 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `HYBRID_SEARCH_ENABLED` | `true` | 关闭后纯向量 |
| `RAG_BM25_WEIGHT` | `0.4` | RRF 中 BM25 权重（0–1） |
| `RAG_HYBRID_CANDIDATES` | `20` | 每查询每路候选数 |
| `QUERY_EXPANSION_ENABLED` | `true` | LLM 查询扩展开关（mock 自动关） |
| `QUERY_EXPANSION_COUNT` | `2` | 额外变体数量（0–5） |
| `RERANK_ENABLED` | `true` | 重排开关（mock/无 Key 自动关） |
| `RERANK_MODEL` | `gte-rerank-v2` | 重排模型 |
| `RERANK_BASE_URL` | 中国区 rerank 接口 | 可换国际区/代理 |
| `RERANK_CANDIDATES` | `20` | 送入重排的候选数 |
| `RERANK_TIMEOUT_SECONDS` | `10` | 重排请求超时 |

`validate_runtime` 增加：`0 <= rag_bm25_weight <= 1`、候选数/超时 > 0、`0 <= query_expansion_count <= 5`。

## 接口与管理页

- `POST /api/kb/search` 响应增加 `"mode"`（如 `hybrid+expand+rerank`）与 `"expanded_queries"`
- 检索预览的 top_k/阈值语义不变；阈值仍作用于向量路
- 聊天检索节点无接口变化，内部走 `HybridRetriever`
- 管理页无需改版；score 含义见上

## 错误处理

- 扩展失败 → 仅用原查询；重排失败 → 保留 RRF 顺序；BM25 异常 → 纯向量；两者都失败 → 现有 502 路径
- 所有失败均记录日志（查询、原因），不向客户端暴露堆栈
- 空知识库：索引为空 → 纯向量（同样为空）→ 现有“未检索到资料”流程

## 测试

- `tests/test_expansion.py`：正常解析、去重/过滤、异常/mock 回退、条数上限
- `tests/test_rerank.py`：假 reranker 重排、失败保留顺序、mock/无 Key 关闭、候选数传递
- `tests/test_hybrid.py`：
  - 精确术语（`ThreadLocal`）经 BM25 命中
  - 语义问题经向量命中
  - 多查询 RRF：两路都命中 > 单路；权重影响排序
  - 关闭混合 → 与纯 `retrieve()` 一致
  - rebuild 后可检索新 chunk；rebuild 失败保留旧索引
- `tests/test_store.py`：`all_chunks()` 两种实现
- `tests/test_config.py`：新默认值与校验
- `tests/test_services.py`：启动后 retriever 已建索引
- `tests/test_kb_api.py`：search 响应含 `mode`/`expanded_queries`；现有断言保持
- 回归：现有 156 个测试全绿；`ruff check` 干净

## 依赖与部署

- 新增运行时依赖：`jieba`、`rank_bm25`、`httpx`（重排 HTTP 客户端）
- 不改 Dockerfile/compose/DB 镜像；`uv.lock` 更新
- `.env.example` 增加新变量；README 说明三阶段链路、mock 行为与单 worker 限制
- 重排接口地址/模型可配；真实调用不在单测覆盖，失败自动降级

## 验收

1. 查询精确术语（如 `ThreadLocal`）能命中，引用正确
2. 语义问题（如“垃圾回收怎么调优”）仍能命中
3. 管理页检索预览能看到 `expanded_queries` 与 `mode`，重排后顺序合理
4. 关闭 `HYBRID_SEARCH_ENABLED` / `QUERY_EXPANSION_ENABLED` / `RERANK_ENABLED` 任一开关，行为按预期回退
5. 上传/编辑/删除后无需重启即可检索到最新内容；重启后索引自动重建
6. mock 模式不产生任何外部扩展/重排调用
