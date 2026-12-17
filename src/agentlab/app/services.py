"""应用服务装配：模型、后端、检索器与图节点。"""

from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from agentlab.app.bootstrap import build_backends
from agentlab.core.config import Settings
from agentlab.core.llm import build_chat_model, build_embeddings
from agentlab.core.memory import SessionMemory
from agentlab.core.trace_links import TraceLinkStore
from agentlab.eval.jobs import EvalJobManager
from agentlab.graph.build import build_graph
from agentlab.graph.nodes import make_nodes
from agentlab.kb import KBManager
from agentlab.mcp import McpClient
from agentlab.rag.expansion import build_expander
from agentlab.rag.hybrid import HybridRetriever
from agentlab.rag.ingest import ingest_corpus_dirs
from agentlab.rag.rerank import build_reranker
from agentlab.rag.store import ChunkStore


@dataclass
class Services:
    """聚合运行时依赖（模型、后端、检索器、知识库、图与评测任务）。"""

    settings: Settings
    chat: BaseChatModel
    embeddings: Embeddings
    store: ChunkStore
    memory: SessionMemory
    trace_links: TraceLinkStore
    graph: object
    kb: KBManager
    retriever: HybridRetriever
    eval_jobs: EvalJobManager

    async def close(self) -> None:
        await self.eval_jobs.cancel_all()
        await self.memory.close()
        await self.trace_links.close()
        await self.store.close()


async def build_services(
    settings: Settings, *, mcp: McpClient | None = None
) -> Services:
    """装配完整应用服务：模型、后端、检索器、知识库与图。"""
    settings.validate_runtime()
    chat = build_chat_model(settings)
    embeddings = build_embeddings(settings)
    store, memory, trace_links = await build_backends(settings)

    retriever = HybridRetriever(
        settings,
        embeddings,
        store,
        expander=build_expander(settings, chat),
        reranker=build_reranker(settings),
    )
    kb = KBManager(
        settings=settings,
        store=store,
        embeddings=embeddings,
        retriever=retriever,
    )
    if settings.ingest_on_startup:
        if not kb.corpus_dir.is_dir():
            raise FileNotFoundError(f"corpus directory not found: {kb.corpus_dir}")
        await ingest_corpus_dirs(
            [kb.corpus_dir, kb.upload_dir],
            store,
            embeddings,
            batch_size=settings.embed_batch_size,
            chunk_size=settings.rag_chunk_size_tokens,
            chunk_overlap=settings.rag_chunk_overlap_tokens,
        )
    await retriever.rebuild()

    nodes = make_nodes(
        chat, embeddings, store, memory, settings, retriever=retriever, mcp=mcp
    )
    return Services(
        settings=settings,
        chat=chat,
        embeddings=embeddings,
        store=store,
        memory=memory,
        trace_links=trace_links,
        graph=build_graph(nodes),
        kb=kb,
        retriever=retriever,
        eval_jobs=EvalJobManager(),
    )
