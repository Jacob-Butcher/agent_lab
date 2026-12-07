"""模型工厂：按配置构建 chat 模型与 embedding 模型；mock 模式返回确定性替身。"""

import asyncio
import hashlib
import math
import time
from collections.abc import AsyncIterator, Iterator

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from agentlab.core.config import Settings


class HashEmbeddings(Embeddings):
    """确定性字符哈希向量；仅用于链路测试，不代表真实语义。"""

    def __init__(self, dim: int = 1024) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [text[i] for i in range(len(text))]
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest, "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class MockChatModel(BaseChatModel):
    """流式模拟模型：回显最后一个问题，用于测试与本地演示。

    ``delay_seconds`` 用于让 mock 演示也能观察到逐字 SSE；测试默认 0。
    """

    delay_seconds: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "mock"

    @staticmethod
    def _answer(messages: list[BaseMessage]) -> str:
        last = str(messages[-1].content) if messages else ""
        return f"这是模拟回答。关于「{last[:40]}」，请以知识库资料为准。[mock#0]"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._answer(messages)))]
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> Iterator[ChatGenerationChunk]:
        for char in self._answer(messages):
            if self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=char))
            if run_manager is not None:
                run_manager.on_llm_new_token(char, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for char in self._answer(messages):
            if self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=char))
            if run_manager is not None:
                await run_manager.on_llm_new_token(char, chunk=chunk)
            yield chunk


def build_chat_model(settings: Settings) -> BaseChatModel:
    """按配置构建 chat 模型；mock 模式返回回显式模拟模型。"""
    settings.validate_runtime()
    if settings.is_mock:
        return MockChatModel(delay_seconds=settings.mock_stream_delay_ms / 1000)
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        temperature=0.2,
        streaming=True,
        timeout=60,
        max_retries=2,
    )


def build_embeddings(settings: Settings) -> Embeddings:
    """按配置构建 embedding 模型；mock 模式返回哈希向量。"""
    settings.validate_runtime()
    if settings.is_mock:
        return HashEmbeddings(dim=settings.embedding_dim)
    kwargs = dict(
        model=settings.embedding_model,
        api_key=settings.resolved_embedding_api_key,
        base_url=settings.resolved_embedding_base_url,
        chunk_size=settings.embed_batch_size,
        check_embedding_ctx_length=False,
    )
    if settings.embedding_send_dimensions:
        kwargs["dimensions"] = settings.embedding_dim
    return OpenAIEmbeddings(**kwargs)
