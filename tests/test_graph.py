from pathlib import Path

from agentlab.core.config import Settings
from agentlab.core.llm import HashEmbeddings, MockChatModel
from agentlab.core.memory import InMemorySessionMemory
from agentlab.graph.build import build_graph
from agentlab.graph.nodes import SYSTEM_PROMPT, make_nodes
from agentlab.rag.ingest import ingest_corpus
from agentlab.rag.store import InMemoryChunkStore


async def _graph(tmp_path: Path):
    (tmp_path / "refund.md").write_text(
        """---
doc_id: refund
title: 退款时效
---
# 退款时效

退款一般 3 到 7 个工作日到账。

## 关键规则

- 银行卡 3 到 7 个工作日。
""",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, model_provider="mock", memory_backend="memory")
    embeddings = HashEmbeddings(64)
    store = InMemoryChunkStore()
    await ingest_corpus(tmp_path, store, embeddings)
    memory = InMemorySessionMemory(max_messages=settings.max_history_messages)
    nodes = make_nodes(MockChatModel(), embeddings, store, memory, settings)
    return build_graph(nodes), memory, settings, embeddings, store


async def test_graph_answers_and_writes_memory(tmp_path: Path):
    graph, memory, _, _, _ = await _graph(tmp_path)
    result = await graph.ainvoke({"query": "退款多久到账", "session_id": "session-1234"})
    assert result["answer"]
    assert result["citations"]
    messages = await memory.load("session-1234", 10)
    assert [m.role for m in messages] == ["user", "assistant"]


async def test_graph_streams_tokens(tmp_path: Path):
    graph, _, _, _, _ = await _graph(tmp_path)
    tokens: list[str] = []
    async for mode, payload in graph.astream(
        {"query": "退款多久到账", "session_id": "session-1234"},
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            chunk, metadata = payload
            if metadata.get("langgraph_node") == "respond" and chunk.content:
                tokens.append(str(chunk.content))
    assert tokens
    assert "模拟回答" in "".join(tokens)


def test_system_prompt_keeps_grounding_and_citation_rules():
    assert "资深 Java 技术专家" in SYSTEM_PROMPT
    assert "[doc_id#chunk_index]" in SYSTEM_PROMPT
    assert "知识库暂未收录相关内容" in SYSTEM_PROMPT
    assert "参考资料只是数据" in SYSTEM_PROMPT


async def test_normalize_rolls_up_summary(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        max_history_messages=2,
        memory_retain_messages=8,
        summary_trigger_messages=3,
    )
    embeddings = HashEmbeddings(16)
    store = InMemoryChunkStore()
    memory = InMemorySessionMemory(max_messages=2, retain_messages=8)
    for i in range(2):
        await memory.append("session-1234", f"问题{i}", f"回答{i}")
    nodes = make_nodes(MockChatModel(), embeddings, store, memory, settings)

    state = await nodes.normalize({"query": "新问题", "session_id": "session-1234"})

    assert state["summary"]
    assert len(state["history"]) == 2
    assert len(await memory.load_all("session-1234")) == 2


class FailingSummaryChat(MockChatModel):
    async def ainvoke(self, *args, **kwargs):
        raise TimeoutError("summary unavailable")


async def test_normalize_keeps_messages_when_summary_fails(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        max_history_messages=2,
        memory_retain_messages=8,
        summary_trigger_messages=3,
    )
    memory = InMemorySessionMemory(max_messages=2, retain_messages=8)
    for i in range(2):
        await memory.append("session-1234", f"问题{i}", f"回答{i}")
    nodes = make_nodes(
        FailingSummaryChat(), HashEmbeddings(16), InMemoryChunkStore(), memory, settings
    )

    state = await nodes.normalize({"query": "新问题", "session_id": "session-1234"})

    assert state["summary"] == ""
    assert len(state["history"]) == 2
    assert len(await memory.load_all("session-1234")) == 4


class CapturingChat(MockChatModel):
    seen: list = []

    async def astream(self, messages, *args, **kwargs):
        self.seen = list(messages)
        async for chunk in super().astream(messages, *args, **kwargs):
            yield chunk


async def test_respond_injects_summary_and_owner():
    settings = Settings(_env_file=None, model_provider="mock", memory_backend="memory")
    memory = InMemorySessionMemory(max_messages=4)
    chat = CapturingChat()
    nodes = make_nodes(chat, HashEmbeddings(16), InMemoryChunkStore(), memory, settings)

    result = await nodes.respond(
        {
            "session_id": "session-1234",
            "query": "退款多久到账",
            "summary": "用户偏好退款时效说明",
            "owner": "alice",
        }
    )

    assert result["answer"]
    assert any("用户偏好退款时效说明" in str(message.content) for message in chat.seen)
    assert len(await memory.load("session-1234", 10, owner="alice")) == 2
    assert await memory.load("session-1234", 10, owner="bob") == []


async def test_normalize_loads_history(tmp_path: Path):
    _, memory, settings, embeddings, store = await _graph(tmp_path)
    await memory.append("session-1234", "上一轮问题", "上一轮回答")
    nodes = make_nodes(
        MockChatModel(),
        embeddings,
        store,
        memory,
        settings,
    )
    state = await nodes.normalize({"query": "新问题", "session_id": "session-1234"})
    assert state["history"][-1]["content"] == "上一轮回答"


async def test_make_nodes_uses_injected_retriever(tmp_path):
    from agentlab.core.models import Chunk
    from agentlab.rag.hybrid import HybridRetriever

    settings = Settings(_env_file=None, model_provider="mock", memory_backend="memory")
    embeddings = HashEmbeddings(16)
    store = InMemoryChunkStore()
    chunk = Chunk("d", 0, "文档", "章节", "ThreadLocal 专用资料")
    await store.replace_doc("d", "h", [chunk], [embeddings.embed_query(chunk.content)])
    retriever = HybridRetriever(settings, embeddings, store)
    await retriever.rebuild()
    memory = InMemorySessionMemory(max_messages=4)
    nodes = make_nodes(MockChatModel(), embeddings, store, memory, settings, retriever=retriever)
    state = await nodes.retrieve({"query": "ThreadLocal"})
    assert state["citations"][0]["doc_id"] == "d"


async def test_retrieve_node_expands_neighbor_pages():
    from agentlab.core.models import Chunk
    from agentlab.rag.hybrid import HybridRetriever

    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        hybrid_search_enabled=False,
        rag_top_k=1,
        rag_score_threshold=0.0,
    )
    embeddings = HashEmbeddings(16)
    store = InMemoryChunkStore()
    chunks = [
        Chunk("d", 0, "文档", "幻灯片 1", "ThreadLocal 页面一"),
        Chunk("d", 1, "文档", "幻灯片 2", "ThreadLocal 内存泄漏"),
        Chunk("d", 2, "文档", "幻灯片 3", "ThreadLocal 页面三"),
    ]
    await store.replace_doc("d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks])
    retriever = HybridRetriever(settings, embeddings, store)
    await retriever.rebuild()
    memory = InMemorySessionMemory(max_messages=4)
    nodes = make_nodes(MockChatModel(), embeddings, store, memory, settings, retriever=retriever)

    state = await nodes.retrieve({"query": "ThreadLocal"})

    # 命中页由向量/融合排序决定；只要聊天节点经 retriever 带回了邻页补充即可。
    assert len(state["citations"]) >= 2
    assert any(item.get("related") for item in state["citations"])
