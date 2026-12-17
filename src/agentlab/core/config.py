"""集中式配置：用 pydantic-settings 从环境变量 / .env 读取所有运行参数。

配置按模型、存储、检索、解析、评测、运行时分组；默认值面向本地演示且可安全启动。
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置；字段按下方注释分组，默认值面向本地演示。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # 模型：chat 与 embedding 可分别配置不同的 base URL 与 Key
    model_provider: Literal["dashscope", "mock"] = "dashscope"
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    chat_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v4"
    embedding_dim: int = 1024
    embed_batch_size: int = 10
    # 向量接口可独立配置：DeepSeek 只提供 chat，没有 /embeddings
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    # 部分厂商（如硅基流动的 BGE）不接受 dimensions 参数，置 false
    embedding_send_dimensions: bool = True
    # mock 模式逐字输出间隔（毫秒）；仅用于本地演示，默认 0 不拖慢测试
    mock_stream_delay_ms: int = 0

    # 存储与会话：向量库位置、Redis 连接与历史消息上限
    postgres_dsn: str = "postgresql://agent:agent@db:5432/agentlab"
    redis_url: str = "redis://redis:6379/0"
    memory_backend: Literal["redis", "memory"] = "redis"
    # 向量库位置：postgres 需要 pgvector；memory 用于无 Docker 的本地演示
    store_backend: Literal["postgres", "memory"] = "postgres"
    session_ttl_seconds: int = 86400
    # 注入 Prompt 的最近消息数；原始保留量与摘要阈值单独配置
    max_history_messages: int = 12
    memory_retain_messages: int = 48
    # 超出窗口的历史滚动压缩为摘要；失败时保留原消息，不丢上下文
    summary_enabled: bool = True
    summary_trigger_messages: int = 24
    summary_max_chars: int = 1200
    summary_timeout_seconds: float = 10.0

    # 检索：向量召回、BM25 混合、查询扩展与重排
    rag_top_k: int = 5
    rag_score_threshold: float = 0.30
    hybrid_search_enabled: bool = True
    rag_bm25_weight: float = 0.4
    rag_hybrid_candidates: int = 20
    query_expansion_enabled: bool = True
    query_expansion_count: int = 2
    rerank_enabled: bool = True
    # 重排服务商：dashscope（gte-rerank）或 siliconflow（/v1/rerank，支持 BGE CrossEncoder）
    rerank_provider: Literal["dashscope", "siliconflow"] = "dashscope"
    rerank_model: str = "gte-rerank-v2"
    rerank_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    # 重排独立 Key；留空回落到 dashscope_api_key
    rerank_api_key: str | None = None
    rerank_candidates: int = 20
    rerank_timeout_seconds: float = 10.0
    # 邻页上下文：命中翻页式文档（PPT/PDF）时附带相邻页；管理页预览不扩展，评测可按 A/B 开关启用
    rag_neighbor_expansion_enabled: bool = True
    rag_neighbor_max_chunks: int = 2
    rag_neighbor_max_tokens: int = 800
    rag_neighbor_min_overlap: float = 0.2
    rag_neighbor_skip_noise: bool = True
    # 切块：按近似 token 计量，代码与表格走独立通道
    rag_chunk_size_tokens: int = 512
    rag_chunk_overlap_tokens: int = 80
    # 解析与上传：语料/上传目录、大小与页数上限、OCR、zip 解压限制
    ingest_on_startup: bool = True
    corpus_dir: str = "data/corpus"
    upload_dir: str = "data/uploads"
    admin_token: str = ""
    max_upload_bytes: int = 50 * 1024 * 1024
    max_doc_pages: int = 100
    max_doc_chars: int = 2_000_000
    image_ocr_enabled: bool = True
    ocr_model: str = "qwen-vl-ocr"

    # 图片 OCR 可以走独立的 OpenAI 兼容端点（例如硅基流动的 Qwen-VL），
    # 不填则回落到 dashscope_base_url / dashscope_api_key。
    ocr_base_url: str | None = None
    ocr_api_key: str | None = None
    max_zip_uncompressed: int = 200 * 1024 * 1024
    max_zip_entries: int = 5000
    demo_dir: str = "demo"

    # 评测：数据目录与题量上限
    eval_dir: str = "data/eval"
    eval_max_questions: int = 500
    eval_max_generate_pairs: int = 100

    # 可观测性：OTLP/HTTP 导出（默认关闭，未配置时与接入前零差异）
    otel_exporter_otlp_endpoint: str = ""
    # 形如 key=value,key2=value2；用于带鉴权的 OTLP 后端
    otel_exporter_otlp_headers: str = ""
    otel_service_name: str = "agentlab"
    otel_sdk_disabled: bool = False
    # 发布版本标识：写入 Langfuse trace version，用于区分发布与实验对比；留空不附加
    app_version: str = ""
    # 反馈关联 TTL：request_id → Langfuse trace_id 映射保留秒数
    feedback_link_ttl_seconds: int = 86400
    # Langfuse：public/secret 均配置时启用 LLM trace；可指向 Cloud / lite / 自托管
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # 区分环境，避免测试 trace 污染生产看板
    langfuse_tracing_environment: str = "default"

    # 运行时：输入长度与日志级别
    max_message_chars: int = 2000
    log_level: str = "INFO"

    # 认证：接入 token-service 的 JWT 校验与 OAuth 登录；默认关闭以保持本地 mock 可用
    auth_enabled: bool = False
    auth_issuer: str = "http://localhost:9000"
    # 留空时由 issuer 推导 /oauth2/jwks、/oauth2/token、/oauth2/authorize
    auth_jwks_uri: str = ""
    auth_token_uri: str = ""
    auth_authorize_uri: str = ""
    auth_audience: str = "agentlab-mcp"
    # public client，走 Authorization Code + PKCE，不持有 client_secret
    auth_client_id: str = "mcp-client"
    auth_redirect_uri: str = "http://localhost:8080/callback"
    auth_scopes: str = "openid profile tools:read tickets:write"
    # 管理接口所需角色；登录后缺失则 403
    auth_admin_roles: str = "SUPPORT"
    # 聊天的额外 scope 要求；留空表示登录即可
    auth_chat_scopes: str = ""
    auth_cookie_name: str = "agentlab_session"
    auth_cookie_secure: bool = False
    auth_session_ttl_seconds: int = 7 * 24 * 3600
    auth_http_timeout_seconds: float = 10.0
    auth_jwks_cache_seconds: int = 300
    # 出站服务身份：client_credentials
    auth_service_client_id: str = "service-client"
    auth_service_client_secret: str = "service-secret"
    auth_service_scope: str = "tools:read"
    # MCP 工具客户端：复用 TOOL_GATEWAY_URL
    tool_gateway_url: str = "http://127.0.0.1:8082/mcp"
    mcp_timeout_seconds: float = 30.0
    mcp_protocol_version: str = "2025-11-25"
    mcp_client_name: str = "agentlab-python"
    # 服务端没有返回 ttlMs 时的 tools/list 缓存时间；0 表示不缓存
    mcp_tools_cache_ttl_seconds: float = 60.0
    # 本地 Gateway 关闭鉴权时设为 false
    mcp_send_auth: bool = True
    # 问答时允许模型调用 MCP 工具；默认关闭，保持原有 RAG 行为
    mcp_chat_enabled: bool = False
    # 允许模型调用的工具名，逗号分隔；留空表示全部
    mcp_chat_tools: str = ""
    mcp_max_tool_rounds: int = 3
    # 意图识别：classify 节点把问题分流到闲聊 / 知识库 / 工具 / 澄清 / 越界
    intent_routing_enabled: bool = False
    intent_confidence_threshold: float = 0.6
    intent_classify_timeout_seconds: float = 3.0
    # 思考过程展示：执行阶段默认开启；模型原始 reasoning 默认关闭
    show_thinking: bool = True
    show_model_reasoning: bool = False
    thinking_max_chars: int = 4000

    @property
    def is_mock(self) -> bool:
        return self.model_provider == "mock"

    @property
    def resolved_auth_jwks_uri(self) -> str:
        return self.auth_jwks_uri or f"{self.auth_issuer.rstrip('/')}/oauth2/jwks"

    @property
    def resolved_auth_token_uri(self) -> str:
        return self.auth_token_uri or f"{self.auth_issuer.rstrip('/')}/oauth2/token"

    @property
    def resolved_auth_authorize_uri(self) -> str:
        return self.auth_authorize_uri or f"{self.auth_issuer.rstrip('/')}/oauth2/authorize"

    @property
    def auth_admin_role_set(self) -> frozenset[str]:
        return frozenset(
            role.strip().upper() for role in self.auth_admin_roles.split(",") if role.strip()
        )

    @property
    def auth_chat_scope_set(self) -> frozenset[str]:
        scopes = self.auth_chat_scopes.replace(",", " ").split()
        return frozenset(scope for scope in scopes if scope)

    @property
    def mcp_chat_tool_set(self) -> frozenset[str]:
        tools = self.mcp_chat_tools.replace(",", " ").split()
        return frozenset(tool for tool in tools if tool)

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.dashscope_base_url

    @property
    def resolved_rerank_api_key(self) -> str:
        return self.rerank_api_key or self.dashscope_api_key

    @property
    def resolved_ocr_base_url(self) -> str:
        return self.ocr_base_url or self.dashscope_base_url

    @property
    def resolved_ocr_api_key(self) -> str:
        return self.ocr_api_key or self.dashscope_api_key

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.dashscope_api_key

    def validate_runtime(self) -> None:
        """校验跨字段约束，在装配前尽早暴露配置错误。"""
        if not self.is_mock and not self.dashscope_api_key:
            raise ValueError("DASHSCOPE_API_KEY is required when MODEL_PROVIDER=dashscope")
        if self.embedding_dim <= 0:
            raise ValueError("EMBEDDING_DIM must be positive")
        if not 0 <= self.mock_stream_delay_ms <= 1000:
            raise ValueError("MOCK_STREAM_DELAY_MS must be between 0 and 1000")
        if self.embedding_base_url and not self.embedding_api_key:
            raise ValueError("EMBEDDING_API_KEY is required when EMBEDDING_BASE_URL is set")
        if self.max_history_messages <= 0:
            raise ValueError("MAX_HISTORY_MESSAGES must be positive")
        if self.memory_retain_messages < self.max_history_messages:
            raise ValueError("MEMORY_RETAIN_MESSAGES must be >= MAX_HISTORY_MESSAGES")
        if self.summary_trigger_messages <= self.max_history_messages:
            raise ValueError("SUMMARY_TRIGGER_MESSAGES must be > MAX_HISTORY_MESSAGES")
        if self.memory_retain_messages < self.summary_trigger_messages:
            raise ValueError("MEMORY_RETAIN_MESSAGES must be >= SUMMARY_TRIGGER_MESSAGES")
        if self.summary_max_chars <= 0:
            raise ValueError("SUMMARY_MAX_CHARS must be positive")
        if self.summary_timeout_seconds <= 0:
            raise ValueError("SUMMARY_TIMEOUT_SECONDS must be positive")
        if self.max_upload_bytes <= 0:
            raise ValueError("MAX_UPLOAD_BYTES must be positive")
        if self.max_doc_pages <= 0:
            raise ValueError("MAX_DOC_PAGES must be positive")
        if self.max_doc_chars <= 0:
            raise ValueError("MAX_DOC_CHARS must be positive")
        if self.max_zip_uncompressed <= 0 or self.max_zip_entries <= 0:
            raise ValueError("MAX_ZIP_UNCOMPRESSED / MAX_ZIP_ENTRIES must be positive")
        if self.eval_max_questions <= 0:
            raise ValueError("EVAL_MAX_QUESTIONS must be positive")
        if not 5 <= self.eval_max_generate_pairs <= 200:
            raise ValueError("EVAL_MAX_GENERATE_PAIRS must be between 5 and 200")
        if not 0.0 <= self.rag_bm25_weight <= 1.0:
            raise ValueError("RAG_BM25_WEIGHT must be between 0 and 1")
        if self.rag_hybrid_candidates <= 0:
            raise ValueError("RAG_HYBRID_CANDIDATES must be positive")
        if not 0 <= self.query_expansion_count <= 5:
            raise ValueError("QUERY_EXPANSION_COUNT must be between 0 and 5")
        if self.rerank_candidates <= 0:
            raise ValueError("RERANK_CANDIDATES must be positive")
        if self.rerank_timeout_seconds <= 0:
            raise ValueError("RERANK_TIMEOUT_SECONDS must be positive")
        if self.rag_neighbor_max_chunks <= 0:
            raise ValueError("RAG_NEIGHBOR_MAX_CHUNKS must be positive")
        if self.rag_neighbor_max_tokens <= 0:
            raise ValueError("RAG_NEIGHBOR_MAX_TOKENS must be positive")
        if not 0.0 <= self.rag_neighbor_min_overlap <= 1.0:
            raise ValueError("RAG_NEIGHBOR_MIN_OVERLAP must be between 0 and 1")
        if self.rag_chunk_size_tokens < 64:
            raise ValueError("RAG_CHUNK_SIZE_TOKENS must be at least 64")
        if not 0 <= self.rag_chunk_overlap_tokens < self.rag_chunk_size_tokens:
            raise ValueError("RAG_CHUNK_OVERLAP_TOKENS must be between 0 and RAG_CHUNK_SIZE_TOKENS")
        if self.auth_enabled:
            if not self.auth_issuer.startswith(("http://", "https://")):
                raise ValueError("AUTH_ISSUER must be an http(s) URL")
            if not self.auth_redirect_uri.startswith(("http://", "https://")):
                raise ValueError("AUTH_REDIRECT_URI must be an http(s) URL")
            if not self.auth_audience or not self.auth_client_id:
                raise ValueError("AUTH_AUDIENCE / AUTH_CLIENT_ID are required when auth is enabled")
            if not self.auth_service_client_id or not self.auth_service_client_secret:
                raise ValueError(
                    "AUTH_SERVICE_CLIENT_ID / AUTH_SERVICE_CLIENT_SECRET are required "
                    "when auth is enabled"
                )
            if self.auth_session_ttl_seconds <= 0 or self.auth_http_timeout_seconds <= 0:
                raise ValueError("AUTH_SESSION_TTL_SECONDS / AUTH_HTTP_TIMEOUT must be positive")
            if self.auth_jwks_cache_seconds <= 0:
                raise ValueError("AUTH_JWKS_CACHE_SECONDS must be positive")
        if self.mcp_timeout_seconds <= 0:
            raise ValueError("MCP_TIMEOUT_SECONDS must be positive")
        if self.mcp_tools_cache_ttl_seconds < 0:
            raise ValueError("MCP_TOOLS_CACHE_TTL_SECONDS must not be negative")
        if not 1 <= self.mcp_max_tool_rounds <= 10:
            raise ValueError("MCP_MAX_TOOL_ROUNDS must be between 1 and 10")
        if not 0.0 <= self.intent_confidence_threshold <= 1.0:
            raise ValueError("INTENT_CONFIDENCE_THRESHOLD must be between 0 and 1")
        if self.intent_classify_timeout_seconds <= 0:
            raise ValueError("INTENT_CLASSIFY_TIMEOUT_SECONDS must be positive")
        if self.thinking_max_chars <= 0:
            raise ValueError("THINKING_MAX_CHARS must be positive")
        if self.feedback_link_ttl_seconds <= 0:
            raise ValueError("FEEDBACK_LINK_TTL_SECONDS must be positive")


@lru_cache
def get_settings() -> Settings:
    """返回进程内缓存的配置单例。"""
    return Settings()
