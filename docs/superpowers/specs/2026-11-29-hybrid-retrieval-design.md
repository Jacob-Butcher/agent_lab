# Agent Lab 混合检索（A1：应用层 BM25 + 向量）设计

日期：2026-11-29
状态：已评审待实现
前置：`2026-11-26-kb-admin-design.md`、`2026-11-26-multi-format-ingest-design.md`

## 背景与目标

当前检索是纯向量（`retriever.retrieve` → pgvector 余弦），存在两个问题：

- 短 query（如“你是”）和任意片段都有 ~0.3 相似度，召回噪声大；
- 精确术语/代码标识符（`ThreadLocal`、`G1`、异常类名）向量表达弱。

目标：**向量检索 + BM25 关键词检索 + RRF 融合**的最小可用版本（A1）：

- 应用层 BM25（`jieba` 分词 + `rank_bm25`），不改 Postgres 镜像、不加扩展
- 启动 ingest 后在内存建索引；上传/编辑/删除后在线重建
- 聊天与管理页「检索预览」共用同一套检索
- 可通过开关回退纯向量

非目标（本版不做）：

- 磁盘缓存/增量索引（后续 A3）
- ParadeDB/`pg_search` 或 `zhparser` 数据库原生 BM25（多 worker/大规模再上）
- rerank、查询改写、引用去噪、短查询跳过检索
- 多进程共享索引（当前单 worker）

## 架构

```
query
 ├─ 向量路：DashScope embedding → pgvector top-N（阈值过滤）
 └─ BM25 路：jieba 分词 → 内存 BM25 top-N（至少一个词命中）
        ↓
   RRF 融合（k=60，BM25 权重可配）
        ↓
   top_k → RetrievalResult（context + citations）
```

### 新增/修改模块

| 文件 | 改动 |
|---|---|
| `src/agentlab/rag/hybrid.py`（新） | `tokenize`、`BM25Index`、`HybridRetriever` |
| `src/agentlab/rag/store.py` | `ChunkStore.all_chunks() -> list[Chunk]`（协议 + InMemory + PG） |
| `src/agentlab/services.py` | 构建 `HybridRetriever`，ingest 后 rebuild；注入 graph 与 KBManager |
| `src/agentlab/graph/nodes.py` | `make_nodes(..., retriever=None)`；retrieve 节点优先用 retriever |
| `src/agentlab/kb.py` | 构造参数新增可选 `retriever`；写操作成功后刷新索引；`search` 走 retriever；响应加 `mode` |
| `src/agentlab/config.py` | 新增 `hybrid_search_enabled`、`rag_bm25_weight`、`rag_hybrid_candidates` |
| `tests/*` | 新增 hybrid 单测；更新 config/services/kb/api 相关测试 |
| `.env.example` / `README.md` | 新配置与混合检索说明 |

## 检索算法

### 分词

```python
def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = [t.strip() for t in jieba.lcut_for_search(lowered) if t.strip()]
    tokens += re.findall(r"[a-z0-9_.#$/\-]+", lowered)
    return [t for t in tokens if any(ch.isalnum() for ch in t)]
```

- `lcut_for_search` 兼顾长词与子词；额外正则保留 `ThreadLocal`、`java.lang`、异常名等代码 token
- 只保留含字母/数字的 token，过滤纯标点

### 两路候选

- 向量路：`store.search(query_embedding, k=RAG_HYBRID_CANDIDATES, threshold=RAG_SCORE_THRESHOLD)`
- BM25 路：对全部 chunk 计算 BM25 分数，过滤 `score > 0`（至少命中一个 query token），取前 `RAG_HYBRID_CANDIDATES`

### RRF 融合

```python
w = settings.rag_bm25_weight          # 默认 0.4
score = 0.0
if dense_rank:  score += (1 - w) / (60 + dense_rank)
if bm25_rank:   score += w / (60 + bm25_rank)
```

- 按 `(doc_id, chunk_index)` 去重后计算；缺失一路只累加另一路
- 按融合分降序取 `top_k`
- 返回的 `Retrieved.score` 为**融合分**（量级 ~0.001–0.03，不再是余弦值）；管理页会显示该分
- 阈值只作用于向量路；BM25 路靠“词项命中”过滤

### 回退

- `HYBRID_SEARCH_ENABLED=false`、索引为空、或 rebuild 失败 → 直接调用现有 `retrieve()` 纯向量路径
- 向量/BM25 任一路异常 → 记录日志，使用另一路；两路都失败按现有方式抛 502

## 索引生命周期

| 时机 | 动作 |
|---|---|
| 启动：`build_services` | 创建 `HybridRetriever` → 启动 ingest → `await rebuild()` |
| 上传/编辑/删除成功 | `KBManager` 在索引写入/删除后 `await retriever.rebuild()` |
| rebuild 失败 | 记录日志；**保留旧索引**（若存在），没有旧索引时 `bm25 = None` 回退纯向量；下次写操作/重启再试 |

- `rebuild` 从 `store.all_chunks()` 拉全量 chunk，分词并构建 `BM25Okapi`
- 在事件循环中用 `asyncio.to_thread` 构建，避免阻塞；用 `asyncio.Lock` 串行化多次 rebuild
- 单 worker 假设：每个进程一份内存索引；后续多 worker 需版本校验或数据库原生 BM25

## 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `HYBRID_SEARCH_ENABLED` | `true` | 关闭后完全走纯向量 |
| `RAG_BM25_WEIGHT` | `0.4` | RRF 中 BM25 权重（0–1，向量权重 = 1 - w） |
| `RAG_HYBRID_CANDIDATES` | `20` | 每路候选数 |
| `RAG_TOP_K` / `RAG_SCORE_THRESHOLD` | 现有 | 最终条数 / 向量路阈值 |

`validate_runtime` 增加：`0 <= rag_bm25_weight <= 1`、`rag_hybrid_candidates > 0`。

## 接口与管理页

- `POST /api/kb/search` 响应增加 `"mode": "hybrid" | "vector"`
- 检索预览的 top_k/阈值语义不变；阈值仍作用于向量路
- 聊天检索节点无接口变化，内部改为 `HybridRetriever`
- 管理页无需改版，仅 score 含义变化（融合分）

## 错误处理

- BM25 构建/查询异常：日志 + 回退（见“回退”）
- 全量 rebuild 期间写入：写操作本身仍由 KBManager 的锁串行化；rebuild 在其后执行
- 空知识库：索引为空 → 纯向量（同样为空）→ 现有“未检索到资料”流程

## 测试

- `tests/test_hybrid.py`：
  - 精确术语：构造 chunk 含 `ThreadLocal`，查询 `ThreadLocal` 时 BM25 路命中并进入结果
  - 语义：查询与某 chunk 语义相近但无词项重合，向量路命中（用 HashEmbeddings 可控构造）
  - RRF：两路都命中的 chunk 排在单路命中之前；权重影响排序
  - 回退：`HYBRID_SEARCH_ENABLED=false` 结果与纯 `retrieve()` 一致
  - rebuild：新增 chunk 后 rebuild 可检索到；rebuild 异常时保留旧索引仍可检索
- `tests/test_store.py`：`all_chunks()` 两种实现
- `tests/test_config.py`：新默认值与校验
- `tests/test_services.py`：启动后 retriever 已建索引；`services.retriever` 存在
- `tests/test_kb_api.py`：search 响应含 `mode`；现有断言保持
- 回归：现有 156 个测试保持全绿；`ruff check` 干净

## 依赖与部署

- 新增运行时依赖：`jieba`、`rank_bm25`（纯 Python，体积小）
- 无需改 Dockerfile/compose/DB 镜像；`uv.lock` 更新
- `.env.example` 增加三个新变量；README 补充混合检索说明与单 worker 限制

## 验收

1. 上传一批含 Java 术语的资料后，查询术语（如 `ThreadLocal`）能命中且引用正确
2. 语义查询（如“垃圾回收怎么调优”）仍能命中
3. 关闭 `HYBRID_SEARCH_ENABLED` 后行为与改造前一致
4. 上传/编辑/删除后无需重启即可检索到最新内容
5. 重启后索引自动重建，检索可用
