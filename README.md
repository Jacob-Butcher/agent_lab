# Agent Lab · Java 知识库问答

基于 RAG 的 Java 技术问答助手：FastAPI + LangGraph + pgvector + Redis，支持流式回答、知识库引用与会话记忆。

## 架构

```
浏览器 → FastAPI(SSE) → LangGraph(normalize → retrieve → respond)
                              ├─ DashScope（chat + embedding）
                              ├─ PostgreSQL + pgvector（知识库）
                              └─ Redis（会话记忆）
```

## 代码结构

| 路径 | 职责 |
|---|---|
| `src/agentlab/app/` | 入口与装配：HTTP 应用、`Services`、后端装配 |
| `src/agentlab/core/` | 公共基础：配置、数据模型、LLM、会话记忆、日志 |
| `src/agentlab/observability/` | OpenTelemetry / Langfuse 可观测性 |
| `src/agentlab/api/` | FastAPI 路由：chat SSE、KB 管理、评测、总览统计 |
| `src/agentlab/graph/` | LangGraph 节点与状态：normalize → retrieve → respond |
| `src/agentlab/rag/` | 检索链路：embedding、pgvector/BM25、RRF、扩展、重排、入库切块 |
| `src/agentlab/parsing/` | 多格式解析（pdf/docx/pptx/txt）与 OCR、资源抽取 |
| `src/agentlab/kb/` | 知识库门面：文件层 / 文档写服务 / 门面 |
| `src/agentlab/eval/` | 评测集存储、生成、任务、指标、评审与编排 |

## 本地开发（无 Docker、无外部服务）

```bash
uv sync
MODEL_PROVIDER=mock MEMORY_BACKEND=memory uv run uvicorn agentlab.app.main:app --reload --port 8080
```

打开 http://localhost:8080 。mock 模式只验证链路，回答是模拟文本，检索质量不代表真实效果。

## 服务器部署

1. 复制环境变量并填写 DashScope Key（Key 必须与 `DASHSCOPE_BASE_URL` 同区域）：

```bash
cp .env.example .env
vi .env
```

2. 构建并启动：

```bash
mkdir -p data/uploads data/eval
sudo chown -R 10001:10001 data/uploads data/eval
docker compose up -d --build
```

> 升级到含混合检索的版本后需重新构建（依赖已变化）：`docker compose up -d --build`。

3. 检查：

```bash
docker compose ps
curl -s localhost:8081/health
docker compose logs -f app
```

4. 打开 `http://<服务器>:8081`（compose 将容器 8080 映射到宿主机 8081）。

首次启动会自动建表并增量入库。

> 区域：默认 `DASHSCOPE_BASE_URL` 为中国北京区域。使用国际区 Key 时请改为
> `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`，并把 `EMBEDDING_MODEL` 改为 `text-embedding-v3`。
> 若修改 `POSTGRES_PASSWORD`，请同步修改 `POSTGRES_DSN`。

## 运营总览

- `/admin`（或 `/admin/`）展示知识库文档/片段、评测集题量与题型分布、最新报告指标、当前检索模式与运行状态。
- 点击最近文档跳转 `/admin/kb?doc=<id>`；点击评测集/报告跳转 `/admin/eval?set=<name>` / `?report=<name>`，页面会自动打开或选中。
- 使用同一个 ADMIN_TOKEN（浏览器会话内保存）。
- 评测目录不可读时总览降级显示知识库数据并给出错误提示。

## 知识库管理

1. 在 `.env` 设置 `ADMIN_TOKEN`（用 `openssl rand -hex 32` 生成；建议只用 ASCII/十六进制字符）

> 修改 `.env` 中任一变量后需重新创建容器生效：
> `docker compose up -d`（或 `docker compose up -d --force-recreate app`）。
> `docker compose restart` 不会重新读取 `env_file`。

2. 打开 `http://<服务器>:8081/admin/kb`，首次进入输入 Token
3. 支持上传 `.md` / `.txt` / `.pdf`（文字版）/ `.docx` / `.pptx`；非 md 文档会先解析为规范化 Markdown 再入库
4. 页/幻灯片编号会保留在引用里；DOCX/PPTX 文档内图片会用 `qwen-vl-ocr` 提取文字（`IMAGE_OCR_ENABLED` 可关闭；PDF 内嵌图片暂不提取）
5. 可查看/编辑正文、删除覆盖版本、做检索预览（看 score 调 `RAG_TOP_K` / `RAG_SCORE_THRESHOLD`）

上传时可填可选 `doc_id`（小写字母/数字/点/下划线/短横线，≤64 字符）；留空自动生成「格式-内容哈希」。`.md` 文件以 frontmatter 的 `doc_id` 为准。

切块策略：

- 按 Markdown 标题层级优先，再按中英文句末标点/换行切句；超长句按逗号/空白回退，重叠只取完整句子。
- PDF/PPT 的页内软换行会先合并；跨页/跨幻灯片被切断的残缺句会整句移到下一页再切块，避免“半句”分块。
- 代码块与 Markdown 表格独立成块，不混入正文；超长代码重复围栏、超长表格重复表头。
- 切块版本和参数进入文档哈希：升级或修改 `RAG_CHUNK_*` 后，下次启动会自动重新 embedding 全部文档（一次性成本）。

上传内容保存在 `data/uploads/`（compose 已挂载）。内置 `data/corpus/` 文档在页面上只读，
编辑后会在 `data/uploads/` 生成同名覆盖版本；删除覆盖版本会自动恢复内置内容。

使用自带 compose 时 `UPLOAD_DIR` 必须保持 `data/uploads`，与挂载路径一致。

非 md 文档的原始文件与图片分别保存在 `$UPLOAD_DIR/.raw/`、`$UPLOAD_DIR/.assets/`（默认 `data/uploads`），删除文档时会一并清理。
扫描版 PDF 暂不支持；`.doc`/`.ppt` 旧格式与 xlsx 暂不支持。只含图片的 DOCX/PPTX 需要开启 `IMAGE_OCR_ENABLED`（且配置 DashScope Key、非 mock）才能入库。

Linux 服务器需在上线前保证 `data/uploads/` 对容器用户（UID 10001）可写（见服务器部署第 2 步）；
SELinux 主机还需为 bind mount 加 `:z`（如 `./data/uploads:/app/data/uploads:z`、`./data/eval:/app/data/eval:z`）。

> 安全提示：未配置 HTTPS 时 Token 可能被网络嗅探；建议用 Caddy/Nginx 反代并启用 TLS。
> 同时建议在反代层限制请求体大小（如 `client_max_body_size 60m`），因为上传接口在鉴权前会先解析 multipart 请求体。

## 检索链路

检索流水线：查询扩展（LLM，可关）→ 向量检索（pgvector）与 BM25（jieba 分词）双路召回 → 加权 RRF 融合 → 重排（DashScope gte-rerank / SiliconFlow CrossEncoder，可关）。

- 回退行为：mock 模式或未配置 Key 时扩展/重排自动关闭；扩展失败仅用原查询；BM25 异常回退纯向量；重排失败保留 RRF 顺序。
- 索引生命周期：启动 ingest 后构建内存 BM25，上传/编辑/删除后自动重建；当前按单 worker 假设（多 worker / 大规模后续再做磁盘缓存或 ParadeDB）；重启后自动重建，无需手动操作。
- `HYBRID_SEARCH_ENABLED=false` 时纯向量；`QUERY_EXPANSION_ENABLED=false` 跳过扩展；`RERANK_ENABLED=false` 跳过重排。
- 管理页检索预览会返回 `mode`（如 `hybrid+expand+rerank`）和 `expanded_queries`，可用于观察各阶段效果；`RAG_BM25_WEIGHT` 默认 `0.4`，调大更偏向精确术语。
- PPT/PDF 等带页码的文档，聊天回答会在排序后附带命中页前后各一页：先过滤目录/封面等噪声页和与 query 无词项重叠的页，再按页合并、去除切块重叠，并受 token 预算截断；**主检索单元仍是 top_k 条**，邻页只进入回答上下文，引用中标记为「相邻页补充」。评测与管理页检索预览默认不扩展；评测页提供「邻页上下文」开关可做 A/B。PPT 标题会进入引用 heading（如「幻灯片 3 / GC 调优」）。
- 依赖变更（jieba/rank_bm25/httpx）：已部署实例需 `docker compose up -d --build`，单独 `up -d` 不会安装新依赖。
- jieba 首次分词会加载词典，启动略慢属正常。

## RAG 评测

1. Docker 镜像包含评测依赖（evalseed/ragas），数据目录为 `data/eval/`（compose 已挂载）
2. 打开 `http://<服务器>:8081/admin/eval`，输入同一个管理 Token
3. 拉取知识库文档 → 生成候选题 → 勾选/编辑后保存为评测集 → 运行评测
4. 生成与评审的模型跟随 `CHAT_MODEL` / `EMBEDDING_MODEL`（默认 `qwen-plus` / `text-embedding-v4`），
   会产生 API 费用；建议先用 20–30 条题、关闭回答评审跑一轮检索指标
5. 评测报告保存在 `data/eval/reports/`，可在页面下载
- 保存后的评测集可在同一页面加载、编辑题目/答案/相关页、增删题目或删除集合；覆盖保存保留创建时间。
- 运行评测时可勾选「邻页上下文（A/B）」，对比开启/关闭邻页扩展时的回答质量指标；报告 `config.expand_neighbors` 记录本次设置。

本地开发需显式安装可选依赖组：`uv sync --group eval`。已部署实例需重新构建镜像
（`docker compose up -d --build`）才会安装评测依赖，单独 `docker compose up -d` 不会生效；
评测依赖会额外增加数百 MB 镜像体积。

使用自带 compose 时 `EVAL_DIR` 必须保持 `data/eval`，与挂载路径一致（同 `UPLOAD_DIR`）。

Linux 服务器首次部署需保证容器用户（UID 10001）可写评测目录：

```bash
mkdir -p data/eval
sudo chown -R 10001:10001 data/eval
```

评测集与报告不入 git，可如下备份：

```bash
tar czf eval-backup.tgz data/eval/sets data/eval/reports
```

> 评测任务为单任务串行执行；页面轮询进度。evalseed 生成与 RAGAS 评审耗时取决于文档量与模型响应。

## 配置说明

| 变量 | 说明 |
|---|---|
| `MODEL_PROVIDER` | `dashscope` 或 `mock` |
| `DASHSCOPE_API_KEY` | DashScope Key，区域需与 base URL 一致 |
| `EMBEDDING_DIM` | 必须与知识库向量维度一致，默认 1024 |
| `POSTGRES_DSN` / `REDIS_URL` | compose 内部地址 |
| `MEMORY_BACKEND` | `redis` 或 `memory` |
| `RAG_TOP_K` / `RAG_SCORE_THRESHOLD` | 检索数量与相似度阈值 |
| `RAG_CHUNK_SIZE_TOKENS` / `RAG_CHUNK_OVERLAP_TOKENS` | 切块大小与重叠（近似 token），默认 `512` / `80` |
| `MAX_HISTORY_MESSAGES` | 传给模型的最近消息数 |
| `MEMORY_RETAIN_MESSAGES` | 记忆后端保留的原始消息数，默认 48 |
| `SUMMARY_ENABLED` | 是否把超出窗口的较早对话滚动压缩为摘要 |
| `SUMMARY_TRIGGER_MESSAGES` / `SUMMARY_MAX_CHARS` | 摘要触发消息数与摘要最大字符数 |
| `SUMMARY_TIMEOUT_SECONDS` | 摘要模型调用超时（秒） |
| `MOCK_STREAM_DELAY_MS` | mock 模式逐字输出间隔（毫秒），默认 0；本地演示设 15 可看到 SSE 流式效果 |
| `LOG_LEVEL` | 应用日志级别：`DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL`，默认 `INFO` |
| `ADMIN_TOKEN` | 知识库管理页令牌，留空则禁用管理接口（503） |
| `UPLOAD_DIR` | 上传文档目录（自带 compose 下须为 `data/uploads`） |
| `MAX_UPLOAD_BYTES` | 单次上传/编辑的最大字节数，默认 50MB |
| `MAX_DOC_PAGES` | PDF 页数 / PPT 幻灯片数上限，默认 100 |
| `MAX_DOC_CHARS` | 解析后正文最大字符数，默认 200 万 |
| `IMAGE_OCR_ENABLED` / `OCR_MODEL` | 图片文字识别开关与模型（mock 模式或未配置 OCR Key 时自动关闭） |
| `OCR_BASE_URL` / `OCR_API_KEY` | 图片 OCR 独立 OpenAI 兼容端点与 Key；留空回落 `DASHSCOPE_BASE_URL` / `DASHSCOPE_API_KEY` |
| `MAX_ZIP_UNCOMPRESSED` / `MAX_ZIP_ENTRIES` | DOCX/PPTX 解压限制（防 zip bomb） |
| `EVAL_DIR` | 评测数据目录，默认 `data/eval` |
| `EVAL_MAX_QUESTIONS` / `EVAL_MAX_GENERATE_PAIRS` | 评测集最大题数（默认 500）/ 单次生成最大题数（默认 100，范围 5–200） |
| `HYBRID_SEARCH_ENABLED` | 混合检索开关，关闭则纯向量，默认 `true` |
| `RAG_BM25_WEIGHT` | RRF 中 BM25 权重（0–1），默认 `0.4` |
| `RAG_HYBRID_CANDIDATES` | 每查询每路候选数，默认 `20` |
| `QUERY_EXPANSION_ENABLED` / `QUERY_EXPANSION_COUNT` | LLM 查询扩展开关 / 额外变体数（0–5），默认 `true` / `2`；mock 自动关 |
| `RERANK_ENABLED` / `RERANK_PROVIDER` / `RERANK_MODEL` | 重排开关 / 服务商（`dashscope` / `siliconflow`）/ 模型，默认 `true` / `dashscope` / `gte-rerank-v2`；mock 或无 Key 自动关 |
| `RERANK_BASE_URL` / `RERANK_API_KEY` | 重排接口地址（DashScope 中国区或 `https://api.siliconflow.cn/v1/rerank`）/ 独立 Key（留空回落 `DASHSCOPE_API_KEY`） |
| `RERANK_CANDIDATES` / `RERANK_TIMEOUT_SECONDS` | 送入重排候选数 / 超时秒数 |
| `RAG_NEIGHBOR_EXPANSION_ENABLED` / `RAG_NEIGHBOR_MAX_CHUNKS` / `RAG_NEIGHBOR_MAX_TOKENS` | 聊天检索邻页扩展开关 / 最多附带页块数 / 邻页 token 预算，默认 `true` / `2` / `800` |
| `RAG_NEIGHBOR_MIN_OVERLAP` / `RAG_NEIGHBOR_SKIP_NOISE` | 邻页与 query 的最小词项重叠比例（默认 `0.2`）/ 跳过目录、封面、致谢等噪声页（默认 `true`） |
| `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_HEADERS` | 可选 OTLP/HTTP 导出地址与认证头（`key=value,key2=value2`）；地址留空则关闭导出 |
| `OTEL_SERVICE_NAME` / `OTEL_SDK_DISABLED` | 服务名（默认 `agentlab`）/ `true` 时显式关闭全部导出 |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | 可选 Langfuse 凭据；两者均配置时启用 LLM trace |
| `LANGFUSE_BASE_URL` | Langfuse 地址，默认 Cloud；可指向本地 lite / 自托管 |
| `LANGFUSE_TRACING_ENVIRONMENT` | 环境标签（`production` / `staging` / `development`），默认 `default` |
| `APP_VERSION` | 发布版本标识，写入 Langfuse trace `version`；留空不附加 |
| `FEEDBACK_LINK_TTL_SECONDS` | `request_id → trace_id` 反馈关联映射保留秒数，默认 `86400` |
| `AUTH_ENABLED` | 是否接入 token-service 的 JWT 认证，默认 `false` |
| `AUTH_ISSUER` / `AUTH_AUDIENCE` | JWT issuer / 必须包含的 audience，默认 `http://localhost:9000` / `agentlab-mcp` |
| `AUTH_JWKS_URI` / `AUTH_TOKEN_URI` / `AUTH_AUTHORIZE_URI` | 留空时由 `AUTH_ISSUER` 推导；Docker 内后端需把前两个指向 `host.docker.internal` |
| `AUTH_CLIENT_ID` / `AUTH_REDIRECT_URI` / `AUTH_SCOPES` | 浏览器登录的 public client、回调地址与请求 scope |
| `AUTH_ADMIN_ROLES` / `AUTH_CHAT_SCOPES` | 管理接口所需角色（默认 `SUPPORT`）/ 聊天额外 scope 要求（默认空） |
| `AUTH_COOKIE_SECURE` / `AUTH_SESSION_TTL_SECONDS` | HTTPS 部署设为 `true` / 会话有效期（默认 7 天） |
| `AUTH_SERVICE_CLIENT_ID` / `AUTH_SERVICE_CLIENT_SECRET` / `AUTH_SERVICE_SCOPE` | 出站 client_credentials 服务身份 |
| `TOOL_GATEWAY_URL` | MCP Gateway 地址（诊断与 `/api/mcp` 工具调用共用） |
| `MCP_TIMEOUT_SECONDS` / `MCP_PROTOCOL_VERSION` | MCP 请求超时（默认 30s）/ 协议版本 |
| `MCP_TOOLS_CACHE_TTL_SECONDS` | 服务端未返回 `ttlMs` 时 tools/list 的客户端缓存时间，默认 60s；0 表示不缓存 |
| `MCP_CLIENT_NAME` / `MCP_SEND_AUTH` | MCP client 标识 / 是否发送 Bearer token（本地无鉴权 Gateway 设 false） |
| `MCP_CHAT_ENABLED` / `MCP_CHAT_TOOLS` / `MCP_MAX_TOOL_ROUNDS` | 问答是否允许模型调用 MCP 工具 / 允许的工具白名单（逗号分隔） / 最大工具轮次（默认 3） |
| `INTENT_ROUTING_ENABLED` | 是否启用意图分流（闲聊 / 知识库 / 工具 / 澄清 / 越界），默认 `false` |
| `INTENT_CONFIDENCE_THRESHOLD` / `INTENT_CLASSIFY_TIMEOUT_SECONDS` | 意图置信度阈值（默认 0.6）/ 分类超时秒数（默认 3） |
| `SHOW_THINKING` / `SHOW_MODEL_REASONING` | 是否展示执行阶段思考过程 / 是否展示模型 reasoning_content，默认 `true` / `false` |
| `THINKING_MAX_CHARS` | 单条 reasoning 事件的最大字符数，默认 4000 |
| `ADMIN_TOKEN` | `AUTH_ENABLED=false` 时的管理页令牌；开启认证后改用 JWT 角色 |

## 认证（可选）

Python Agent 支持接入同项目的 Java `token-service`（Spring Authorization Server）：

- **入站**：校验 `Authorization: Bearer <JWT>` 或浏览器会话，按 roles/scopes 授权；
- **出站**：优先透传调用方 token；无调用方时用 `client_credentials` 获取服务 token。

默认 `AUTH_ENABLED=false`，行为与接入前完全一致。开启步骤：

```bash
# 1. 启动 token-service（默认 http://localhost:9000）
cd ../java-tool-gateway/token-service && mvn spring-boot:run

# 2. .env 写入（本地 uvicorn:8080）
AUTH_ENABLED=true
AUTH_ISSUER=http://localhost:9000
AUTH_AUDIENCE=agentlab-mcp
AUTH_REDIRECT_URI=http://localhost:8080/callback
AUTH_ADMIN_ROLES=SUPPORT
AUTH_SERVICE_CLIENT_ID=service-client
AUTH_SERVICE_CLIENT_SECRET=service-secret

# 3. 启动应用
MODEL_PROVIDER=mock MEMORY_BACKEND=memory STORE_BACKEND=memory \
  uv run uvicorn agentlab.app.main:app --port 8080
```

浏览器打开 `http://localhost:8080`，未登录会先进入 `/login` 登录页；点「登录」跳转 token-service 表单登录（默认 `demo/demo`），回调后建立 HttpOnly 会话并回到问答页。退出登录会同时退出 token-service，并回到 `/login`。管理页同样走该登录态，`demo` 用户拥有 `SUPPORT` 角色。

| 路径 | 要求 |
|---|---|
| `POST /api/chat`、`GET /api/sessions/*` | 已登录；配置 `AUTH_CHAT_SCOPES` 后还需对应 scope |
| `/api/kb/*`、`/api/eval/*`、`/api/stats/*`、`/api/auth/diagnostics`、`/admin*` | 管理员角色（`AUTH_ADMIN_ROLES`） |
| 其他静态页面 | 公开 |

API 客户端可直接带 Bearer token：

```bash
TOKEN=$(curl -s -X POST http://localhost:9000/oauth2/token \
  -u 'service-client:service-secret' \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'grant_type=client_credentials&scope=tools%3Aread' | jq -r .access_token)

curl -s -X POST http://localhost:8080/api/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"session-1234","message":"退款多久到账"}'
```

出站诊断（需要管理员登录态；`service-client` token 只有 `tools:read`，没有 `SUPPORT` 角色）：

```bash
# 浏览器登录 demo/demo 后，访问：
curl -s http://localhost:8080/api/auth/diagnostics --cookie 'agentlab_session=<会话 Cookie>'
```

管理员访问时优先透传自己的 token，因此下游 Gateway 看到的也是同一个用户身份。

> 说明：会话保存在进程内存，多副本需粘性会话或改用 Redis；access token 15 分钟过期，服务端用 refresh token 自动续期。生产必须使用 HTTPS 并设置 `AUTH_COOKIE_SECURE=true`，同时替换 token-service 的 demo 凭据。退出登录会同时跳转 token-service `GET /logout` 清除其 `JSESSIONID`；token-service 的 `AUTH_LOGOUT_REDIRECT_URI` 建议设为 Python 应用首页，退出后自动回来。

### 会话记忆

- 记忆按 `Principal.subject + session_id` 隔离；认证关闭时使用 `anonymous`。客户端只能选择 `session_id`，不能指定归属。
- Redis key 形如 `session:<owner_hash>:<session_id>:messages`，摘要存同前缀的 `:summary`；旧的无归属 key 不自动迁移。
- Prompt 默认注入最近 `MAX_HISTORY_MESSAGES=12` 条消息；原始消息最多保留 `MEMORY_RETAIN_MESSAGES=48` 条。
- 超过 `SUMMARY_TRIGGER_MESSAGES=24` 时，`normalize` 会把较早消息与已有摘要压缩成新摘要，成功后才裁剪旧消息；摘要失败不影响本轮回答。
- 页面刷新或重新登录后，前端调用 `GET /api/sessions/{session_id}/messages` 恢复当前用户的历史气泡；不同用户登录看到的是空历史。

### Docker 联调（Python + token-service + gateway）

仓库根目录提供 `docker-compose.auth.yml`，一次启动三个服务；Java 构建上下文是同级目录 `../java-tool-gateway`：

```bash
cd /path/to/agent-lab
cp .env.example .env          # 至少确认 DASHSCOPE_API_KEY（或 MODEL_PROVIDER=mock）

docker compose -f docker-compose.auth.yml up -d --build
docker compose -f docker-compose.auth.yml ps
curl -s localhost:8081/health
curl -s localhost:9000/oauth2/jwks
curl -s localhost:8082/health
```

打开 `http://localhost:8081`，点“登录”，使用 `demo / demo`。登录后聊天、管理页和 `/api/auth/diagnostics` 都应可用。

本地默认走 `MODEL_PROVIDER=mock` + 内存后端，不需要 PostgreSQL/Redis；要联调真实 RAG，请改用主 `docker-compose.yml` 并补齐 db/redis。

远程服务器上浏览器访问的地址不是 `localhost` 时，必须同时设置两个公开地址：

```bash
AUTH_PUBLIC_ORIGIN=http://192.168.1.10:9000 \
APP_PUBLIC_ORIGIN=http://192.168.1.10:8081 \
docker compose -f docker-compose.auth.yml up -d --build
```

- `AUTH_PUBLIC_ORIGIN` 同时作为 JWT 的 `iss`、浏览器 authorize/token 地址；
- `APP_PUBLIC_ORIGIN/callback` 是登录回调，必须与 token-service 注册的 redirect URI 一致；
- 容器之间仍走 `token-service:9000` / `tool-gateway:8082`，不要改成 localhost；
- HTTPS 域名部署时使用 `https://...` 并设置 `AUTH_COOKIE_SECURE=true`。

常见问题：

| 现象 | 排查 |
|---|---|
| 登录后回调 401/redirect_uri 错误 | `APP_PUBLIC_ORIGIN/callback` 与 token-service 的 `AUTH_MCP_REDIRECT_URIS` 不一致 |
| 页面能打开但聊天一直 401 | app 容器的 `AUTH_JWKS_URI`/`AUTH_TOKEN_URI` 没指向 `http://token-service:9000/...` |
| 管理员接口 403 | 当前 token 没有 `SUPPORT` 角色；用 `demo/demo` 用户 |
| 浏览器跳转到自己的 localhost | `AUTH_PUBLIC_ORIGIN` 仍是默认值，远程部署要改成服务器可达地址 |

## 意图识别

`INTENT_ROUTING_ENABLED=true` 时，图在 `normalize` 之后增加 `classify` 节点：

```text
normalize → classify
  ├─ chit_chat      → respond（闲聊，跳过检索）
  ├─ kb_question    → retrieve → respond（纯 RAG）
  ├─ tool_use       → respond（只调用 MCP 工具，不走 RAG）
  ├─ clarify        → respond（提示补充信息）
  └─ out_of_scope   → respond（说明能力边界）
```

分类策略：

1. **规则优先**：问候/感谢 → 闲聊；天气/气温等词且 MCP 开启 → 工具；过短或过于模糊 → 澄清。
2. **模型兜底**：其余问题让 chat 模型输出 `{"intent": "...", "confidence": ...}`；
   分类前会读取 MCP `tools/list`（带缓存），把工具名/描述放进提示词；
   低于 `INTENT_CONFIDENCE_THRESHOLD` 时回退 `kb_question`。
3. **失败降级**：分类超时/解析失败回退 `kb_question`，不影响正常问答。
4. **工具绑定收紧**：只有 `tool_use` 才把 MCP 工具绑定给模型；`kb_question` 不会误调工具。

SSE 会额外发送：

```text
event: intent
data: {"intent": "chit_chat"}
```

同时写入当前 span 的 `chat.intent` 属性，便于在 Langfuse/OTel 中统计。

## MCP 工具调用（Python 客户端）

Python 侧新增最小 MCP Streamable HTTP 客户端，可调用 Java `tool-gateway` 暴露的工具：

| 接口 | 说明 |
|---|---|
| `GET /api/mcp/tools` | 列出 Gateway 当前工具 |
| `POST /api/mcp/tools/{name}/call` | 调用工具，body `{"arguments": {...}}` |

认证顺序：

1. 已登录用户：透传用户 access token；
2. 无用户上下文：使用 `service-client` 的 client_credentials token；
3. `MCP_SEND_AUTH=false`：不发送 Authorization（仅本地无鉴权 Gateway）。

示例：

```bash
TOKEN=$(curl -s -X POST http://localhost:9000/oauth2/token \
  -u 'service-client:service-secret' \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'grant_type=client_credentials&scope=tools%3Aread' | jq -r .access_token)

curl -s http://localhost:8080/api/mcp/tools \
  -H "Authorization: Bearer $TOKEN"

curl -s -X POST http://localhost:8080/api/mcp/tools/get_weather/call \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"arguments":{"city":"北京"}}'
```

MCP 客户端会缓存 `tools/list`：

- 服务端返回 `ttlMs` 时按其过期；
- `ttlMs=0` 时不缓存；
- 未返回 `ttlMs` 时使用 `MCP_TOOLS_CACHE_TTL_SECONDS` 兜底；
- `cacheScope=public` 按 Gateway 共享，`private` 按 token 隔离；
- session 重建时自动清空缓存。

分类节点和工具执行节点复用同一份缓存，同一次问答最多只发一次 `tools/list`。

两个 Docker 网络部署时，`TOOL_GATEWAY_URL` 用 `http://host.docker.internal:8082/mcp`；
同一个认证栈内用 `http://tool-gateway:8082/mcp`。

### 问答中调用 MCP 工具

设置：

```env
MCP_CHAT_ENABLED=true
# 留空表示允许全部工具；也可以只放行指定工具
MCP_CHAT_TOOLS=get_weather
MCP_MAX_TOOL_ROUNDS=3
```

开启后，`respond` 节点会把 Gateway 的工具 schema 绑定给模型：

1. 模型判断是否需要调用工具；
2. 需要时按工具调用参数执行 MCP `tools/call`；
3. 工具结果作为 `ToolMessage` 回填给模型；
4. 最多执行 `MCP_MAX_TOOL_ROUNDS` 轮，然后生成最终回答。

工具不可用、Gateway 401、模型不支持 tool calling 时会自动回退到纯 RAG，不影响聊天。工具调用使用的是当前用户 token；没有用户上下文时使用 service token。

## 思考过程

开启 `SHOW_THINKING=true` 后，SSE 会额外发送执行阶段：

```text
event: thinking
data: {"stage": "intent", "status": "done", "intent": "kb_question"}
data: {"stage": "retrieval", "status": "started", "query": "Spring 事务"}
data: {"stage": "retrieval", "status": "done", "count": 5}
data: {"stage": "generation", "status": "started"}
```

工具调用时还会发送：

```text
event: thinking
data: {"stage": "tool_call", "tool": "get_weather", "arguments": "{\"city\": \"杭州\"}"}
data: {"stage": "tool_result", "tool": "get_weather", "isError": false, "preview": "杭州大雨"}
```

前端每条回答下会用可折叠的“思考过程”面板展示这些步骤，生成中自动展开，完成后折叠。

如果模型返回 `reasoning_content`，设置 `SHOW_MODEL_REASONING=true` 后会额外发送：

```text
event: reasoning
data: {"text": "先判断用户想查询天气……"}
```

模型推理默认关闭，原因：

- 不是所有模型都返回 reasoning；
- 可能包含不准确假设、系统提示词或敏感上下文；
- 输出更长、成本更高。

## 停止生成

聊天生成过程中前端会显示“停止”按钮：

- 请求体携带 `request_id`；
- 点击停止调用 `POST /api/chat/cancel`，再 abort 当前 SSE；
- 后端取消对应的 LangGraph/LLM 任务，释放会话锁；
- 已输出的部分内容保留，并显示“已停止生成”；
- 同一个 `session_id` 可以立即发送下一个问题，不必等上一条完整返回。

注意：

- 被停止的一轮默认不写入会话记忆；
- 已经执行的有副作用 MCP 工具（如创建工单）不会回滚；
- 生成中按 Enter 不会重复提交，需要使用停止按钮。

## 可观测性（OpenTelemetry）

主应用启动时装配一个全局 `TracerProvider`。FastAPI 的内置埋点会自动产出 HTTP 请求 span，无需额外 instrumentation 包；`/api/chat` 的 SSE 兜底错误会把异常类型/摘要写入当前 span 并置为 ERROR。默认不配置任何 OTLP 地址时整条链路为 no-op，行为与接入前一致；`mock` 模式同样保持 no-op。

本地查看链路（Jaeger）：

```bash
# 先取消 docker-compose.yml 中 jaeger 段注释
docker compose up -d jaeger
# .env 增加：OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318
docker compose up -d app
open http://localhost:16686
```

### Langfuse（LLM trace）

配置 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`（以及可选的 `LANGFUSE_BASE_URL`）即可启用：

- `/api/chat` 每轮对话一条 trace，`trace_name=chat-response`，同一 `session_id` 归组；根 observation 为 `chat-response`（输入=用户消息，输出=助手回答），回答生成与查询扩展以 generation 呈现，并带 `chat` 标签。
- trace 元数据包含 `request_id` / `feature=chat`，根 observation 元数据包含 `intent`、`retrieval_ran`、`retrieval_count`、`tool_used`、`answer_empty`；检索步骤以 `retrieve-context`（`retriever` 类型）呈现，MCP 工具调用以 `call-tool`（`tool` 类型）呈现，便于按步骤筛选与评估。
- generation 输出会附带模型的 reasoning（`reasoning_content`，兼容流式 chunk 与 `response_metadata`），便于在 trace 中复盘思考过程。
- 导出前脱敏（`mask_otel_spans`）：所有 span 字符串属性中的 `mcp_token`、`access_token`、`authorization`、`api_key`、`password` 等敏感 JSON 字段、JWT 与 Bearer token 会替换为 `[REDACTED]` / `[REDACTED_JWT]`，避免 MCP JWT 进入 Langfuse。
- 评测回答与评审分别以 `eval-answer` / `eval-judge` observation 呈现，带输入输出与 `eval` 标签。
- `LANGFUSE_TRACING_ENVIRONMENT` 区分环境，避免测试 trace 混入生产看板；Cloud、本地 lite、自托管只改 `LANGFUSE_BASE_URL`，接入代码不变；凭据缺失或后端不可达时对话不受影响，仅后台导出失败。

本地 lite 验证：

```bash
uvx langfuse-lite serve --port 3000
# .env：LANGFUSE_BASE_URL=http://localhost:3000，任意非空 PUBLIC/SECRET KEY
# 可选集成测试：
LANGFUSE_TEST_BASE_URL=http://localhost:3000 uv run pytest tests/test_langfuse_tracing.py -q
```

### Badcase 迭代闭环（Langfuse）

在 Langfuse trace 基础上提供「线上反馈/隐式信号 → 人工分诊 → 坏例数据集 → 离线实验回归」链路（需真实 DashScope Key 且非 mock 模式；未配置 Langfuse 时全部 no-op）：

- **trace 归属**：trace 额外携带 `user_id`（认证 subject 或 `anonymous`）与 `version`（`APP_VERSION`，留空不附加）。
- **线上反馈**：`POST /api/chat/feedback`（前端回答气泡下 👍/👎）按 `request_id` 反查 `(owner, request_id) → trace_id` 映射（Redis 共享，TTL `FEEDBACK_LINK_TTL_SECONDS`），写入 `user_feedback`（BOOLEAN，1=有用/0=没帮助）与可选 `user_feedback_reason`（CATEGORICAL：`wrong_answer`/`missing_context`/`irrelevant`/`citation_error`/`other`）。
- **确定性隐式信号**：`/api/chat` 结束时写入 `answer_empty`、`retrieval_empty`、`tool_error`、`cancelled`、`error` 评分，用于筛选潜在坏例。
- **坏例入库**（需先在 Langfuse 创建同名 Dataset 或直接由脚本幂等创建）：

```bash
# 把本地 data/eval/sets/*.json 导入 Langfuse Dataset（默认 agentlab-badcases）
uv run python scripts/langfuse_badcase.py import-sets
uv run python scripts/langfuse_badcase.py import-sets --set smoke

# 把人工确认过的 trace 提升为坏例（expected_output 必须人工确认，链接回原 trace）
uv run python scripts/langfuse_badcase.py promote-trace \
  --trace-id <trace_id> --question "用户问题" --expected-answer "人工确认答案" \
  --relevant gc-tuning:3 --category retrieval_miss --severity P1
```

- **离线回归实验**（复用检索指标 `recall@1/3/5`、`mrr`、`ndcg`、`negative_fp`、规则检查，可选 RAGAS/fallback 回答评审；配置快照记入 experiment metadata）：

```bash
uv run python scripts/run_langfuse_experiment.py
uv run python scripts/run_langfuse_experiment.py --judge --expand-neighbors --run-name release-2026-12-17
```

- **负向 trace 自动入队**（默认条件 `user_feedback=0`、`answer_empty=1`、`retrieval_empty=1`、`error=1`、`tool_error=1`、`cancelled=1`，最近 24 小时，最多 50 条，自动跳过已入队 trace）：

```bash
uv run python scripts/langfuse_queue_triage.py --dry-run
uv run python scripts/langfuse_queue_triage.py --hours 72 --limit 100 --environment production
uv run python scripts/langfuse_queue_triage.py --score user_feedback=0 --score error=1
```

建议在 Langfuse UI 建好 `failure_category`（CATEGORICAL）、`severity` 等 Score Config 与 Annotation Queue，按 `user_feedback=0`、`answer_empty=1`、`retrieval_empty=1`、`error=1` 过滤线上 trace 分诊；注意 Score Config 与 Annotation Queue 创建后不可删除/修改，先确认命名后再全量使用。

## 验收清单（服务器）

- [ ] `docker compose up -d --build` 后 app/db/redis 均正常
- [ ] `curl localhost:8081/health` 返回 200
- [ ] 页面能流式回答，引用卡片出现
- [ ] 同一会话第二轮能引用上一轮内容
- [ ] 重启 app 后会话历史仍在
- [ ] 重启后不重复入库（内容哈希去重）
- [ ] 上传 txt/pdf/docx/pptx 后能在列表看到，检索结果带页/幻灯片编号（pdf/pptx）
- [ ] `docker compose logs app` 无未处理异常
- [ ] `/admin/eval` 能拉取文档、生成候选、保存评测集并跑出报告

## 测试

```bash
uv run pytest -q
uv run ruff check .
```

## 故障排查

| 现象 | 排查 |
|---|---|
| 启动失败提示 API Key | `.env` 是否填写、区域是否匹配 |
| 启动失败提示维度 | `EMBEDDING_DIM` 与知识库向量维度是否一致 |
| 回答不流式 | 反代是否缓冲；响应已设置 `X-Accel-Buffering: no` |
| 检索无结果 | 查看启动入库日志；确认语料存在且 embedding 成功 |
| Redis 连接失败 | `docker compose ps` 查看 redis 健康状态 |
