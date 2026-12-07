"""集中式配置：用 pydantic-settings 从环境变量 / .env 读取所有运行参数。

配置按模型、存储、检索、解析、评测、运行时分组；默认值面向本地演示且可安全启动。
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置；字段按下方注释分组，默认值面向本地演示。"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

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

    # 存储与会话：向量库位置、Redis 连接与历史消息上限
    postgres_dsn: str = "postgresql://agent:agent@db:5432/agentlab"
    redis_url: str = "redis://redis:6379/0"
    memory_backend: Literal["redis", "memory"] = "redis"
    # 向量库位置：postgres 需要 pgvector；memory 用于无 Docker 的本地演示
    store_backend: Literal["postgres", "memory"] = "postgres"
    session_ttl_seconds: int = 86400
    max_history_messages: int = 12

    # 检索：向量召回、BM25 混合、查询扩展与重排
    rag_top_k: int = 5
    rag_score_threshold: float = 0.30
    hybrid_search_enabled: bool = True
    rag_bm25_weight: float = 0.4
    rag_hybrid_candidates: int = 20
    query_expansion_enabled: bool = True
    query_expansion_count: int = 2
    rerank_enabled: bool = True
    rerank_model: str = "gte-rerank-v2"
    rerank_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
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
    max_zip_uncompressed: int = 200 * 1024 * 1024
    max_zip_entries: int = 5000
    demo_dir: str = "demo"

    # MCP 只读服务：单次工具调用超时（秒）
    mcp_tool_timeout_seconds: float = 180.0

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
    # Langfuse：public/secret 均配置时启用 LLM trace；可指向 Cloud / lite / 自托管
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # 区分环境，避免测试 trace 污染生产看板
    langfuse_tracing_environment: str = "default"

    # 运行时：输入长度与日志级别
    max_message_chars: int = 2000
    log_level: str = "INFO"

    @property
    def is_mock(self) -> bool:
        return self.model_provider == "mock"

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.dashscope_base_url

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.dashscope_api_key

    def validate_runtime(self) -> None:
        """校验跨字段约束，在装配前尽早暴露配置错误。"""
        if not self.is_mock and not self.dashscope_api_key:
            raise ValueError("DASHSCOPE_API_KEY is required when MODEL_PROVIDER=dashscope")
        if self.embedding_dim <= 0:
            raise ValueError("EMBEDDING_DIM must be positive")
        if self.embedding_base_url and not self.embedding_api_key:
            raise ValueError("EMBEDDING_API_KEY is required when EMBEDDING_BASE_URL is set")
        if self.max_history_messages <= 0:
            raise ValueError("MAX_HISTORY_MESSAGES must be positive")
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
        if self.mcp_tool_timeout_seconds <= 0:
            raise ValueError("MCP_TOOL_TIMEOUT_SECONDS must be positive")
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
            raise ValueError(
                "RAG_CHUNK_OVERLAP_TOKENS must be between 0 and RAG_CHUNK_SIZE_TOKENS"
            )


@lru_cache
def get_settings() -> Settings:
    """返回进程内缓存的配置单例。"""
    return Settings()
