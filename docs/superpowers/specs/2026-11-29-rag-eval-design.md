# Agent Lab RAG 评测集与评测脚本设计

日期：2026-11-29
状态：已评审待实现
目的：在实施查询扩展/混合检索/重排之前，建立可重复的基线评测；优化后复用同一套问题集对比。

## 目标

- 从**生产知识库**拉取规范化文档，构建 20–30 条带 `doc_id + 页码` 真值的评测集
- 提供评测脚本：**检索指标**（recall@k / MRR / nDCG / 负例误报）+ **回答质量**（LLM 评审 correctness / faithfulness）
- 同一问题集可在优化前后重复运行，输出可对比报告
- 评测数据与报告不污染仓库；Token/Key 不落库、不打印

非目标：

- 全自动生成问题且不经人工审核
- 复杂 LLM 评审（多模型投票、统计显著性）；本版只做单次评分
- CI 集成、多轮对话评测
- 评测集覆盖所有文档；先覆盖主要主题

## 数据流

```
服务器 /api/kb/docs（ADMIN_TOKEN）
  → 规范化 Markdown 落盘 data/eval/source/（gitignored）
  → 人工审阅后编写 data/eval/questions.jsonl（提交）
  → run_eval.py 通过 API 跑检索/回答
       → reports/eval-<timestamp>.json（gitignored）
```

## 文档拉取

`scripts/eval/fetch_docs.py`：

- 参数：`--url`（默认 `http://192.168.5.9:8081`）、`--out`（默认 `data/eval/source`）
- Token 读取顺序：环境变量 `AGENTLAB_ADMIN_TOKEN` → 文件 `~/.config/agentlab/admin_token`
- 调 `GET /api/kb/docs` 拿列表 → 对每个 `doc_id` 调 `GET /api/kb/docs/{doc_id}` 拉正文
- 写入 `<out>/<doc_id>.md`（保留 `## 第 N 页`/`## 幻灯片 N` 标题），生成 `manifest.json`（doc_id/title/source/长度）
- 不记录、不打印 Token；请求失败给出明确错误
- `.gitignore` 增加 `data/eval/source/`

## 评测集格式

`data/eval/questions.jsonl`，一行一题：

```json
{"id":"q001","question":"ThreadLocal 为什么会造成内存泄漏？","type":"factual","relevant":[{"doc_id":"pdf-b9f91f55c5","page":3}],"reference_answer":"...","notes":""}
{"id":"q020","question":"...","type":"negative","relevant":[],"reference_answer":"知识库中未找到明确依据","notes":"库内无此内容"}
```

字段：

| 字段 | 说明 |
|---|---|
| `id` | 唯一，如 `q001` |
| `question` | 用户问法（覆盖术语型、同义改写、短问题） |
| `type` | `factual` / `semantic` / `negative` |
| `relevant` | 真值：`doc_id` + `page`（页码来自标题 `第 N 页`/`幻灯片 N`）；negative 为空数组 |
| `reference_answer` | 参考答案，供 LLM 评审对照；negative 为“知识库中未找到明确依据” |
| `notes` | 出题依据/备注 |

出题流程：

1. 拉取文档后，按文档主题人工/LLM 起草候选题（每题标注来源页）
2. **人工审核**：去掉答案不在文档里的题、合并重复题、补充负例
3. 首批 20–30 条，覆盖每份文档的主要主题；负例 3–5 条
4. 问题集提交到 git；源文档不提交

## 评测脚本

`scripts/eval/run_eval.py`：

- 参数：`--url`、`--questions`、`--top-k 10`、`--threshold`（可选，覆盖默认）、`--no-answer`、`--no-judge`、`--out`
- 鉴权：搜索调用带 `X-Admin-Token`（同 Token 读取顺序）
- 检索评测：`POST /api/kb/search`（top_k=10, threshold 可选）
  - 页码匹配：从结果 `heading` 解析 `第 N 页` 或 `幻灯片 N`；`doc_id` 精确匹配
  - 指标：recall@1/3/5、MRR@10、nDCG@10（二值相关）、负例题误报率（返回 ≥1 条即误报）
- 回答评测（默认开启，`--no-answer` 关闭）：
  - 对每题调 `POST /api/chat`（SSE），收集 `done` 的 answer/citations
  - LLM 评审（默认开启，`--no-judge` 关闭）：用 DashScope chat（`DASHSCOPE_API_KEY`，读取 `~/.config/agentlab/dashscope_key` 或环境变量）按 rubric 打分
  - 评分：`correctness` 1–5（与参考答案是否一致）、`faithfulness` 1–5（回答是否能被引用/资料支撑）；输出 JSON，解析失败记 0 并 warning
- 报告：JSON（配置快照 + 每题明细 + 聚合分）+ 终端 Markdown 摘要
- 配置快照：记录 top_k、threshold、model、以及（后续）hybrid/expansion/rerank 开关，便于前后对比

## 安全与隐私

- Token/Key 只放 `~/.config/agentlab/`（600）或环境变量，不写仓库、不打印、不进报告
- `data/eval/source/`、`data/eval/reports/` 加入 `.gitignore`
- 报告中保留少量检索片段用于排错；默认 gitignore
- 问题集/参考答案可提交（不含原文大段摘录）

## 测试（不依赖网络）

- `tests/test_eval_metrics.py`：
  - 页码解析与 `doc_id+page` 匹配
  - recall@k / MRR / nDCG 计算（手算 fixture）
  - 负例误报判定
  - SSE 解析（复用/抽取解析函数，喂固定文本）
  - 评审 JSON 解析（正常/异常）
- 脚本函数化，便于单测；网络调用层薄

## 依赖与运行

- 依赖：`httpx`（脚本已可用的 dev 依赖）；LLM 评审复用 `langchain-openai`
- 运行位置：在 Mac 上对服务器跑（推荐），或服务器上对 localhost 跑
- 需要：服务器 URL、`ADMIN_TOKEN`、`DASHSCOPE_API_KEY`（评审用；只用检索指标时可省略）

## 验收

1. `fetch_docs.py` 成功拉取生产库全部文档到 `data/eval/source/`
2. 提交 20–30 条经人工审核的 `questions.jsonl`（含 3–5 条负例）
3. `run_eval.py` 在当前（纯向量）服务上输出检索指标与回答评分；报告落盘
4. 同一命令可在完成检索优化后重复运行，报告可直接对比
5. 单测全绿、ruff 干净；Token/Key 未进入 git
