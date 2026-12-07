"""查询扩展：用 LLM 生成同义/术语变体，超时或失败时退回原查询。"""

import asyncio
import logging
import re
from typing import Protocol

from agentlab.core.config import Settings

logger = logging.getLogger(__name__)

# 扩展只是锦上添花：超时即放弃并保留原查询，避免拖慢首字延迟。
EXPANSION_TIMEOUT_SECONDS = 10.0
MAX_QUERY_CHARS = 200
_NUMBERING = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s*")

PROMPT = (
    "你是检索查询扩展助手。请针对用户问题生成 {count} 条用于知识库检索的查询，"
    "覆盖同义表达、英文缩写、相关术语。每行一条，不加编号，不加解释。"
)


class QueryExpander(Protocol):
    """查询扩展协议，返回至少包含原查询的查询列表。"""

    async def expand(self, query: str) -> list[str]: ...


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


class LlmQueryExpander:
    """基于 chat 模型的查询扩展实现，结果去重并限制条数。"""

    def __init__(self, chat, count: int) -> None:
        self.chat = chat.bind(temperature=0) if hasattr(chat, "bind") else chat
        self.count = max(0, min(5, count))

    async def expand(self, query: str) -> list[str]:
        if self.count <= 0:
            return [query]
        try:
            from langchain_core.messages import HumanMessage

            reply = await asyncio.wait_for(
                self.chat.ainvoke(
                    [
                        HumanMessage(
                            content=PROMPT.format(count=self.count)
                            + f"\n问题：{query}"
                        )
                    ]
                ),
                timeout=EXPANSION_TIMEOUT_SECONDS,
            )
            raw = _text(reply.content)
        except Exception as exc:
            logger.warning("query expansion failed: %s", exc)
            return [query]

        # 原查询始终排第一：即便模型生成失败或偏离，也保证至少有一次正常检索。
        results = [query]
        seen = {query.strip().lower()}
        for line in raw.splitlines():
            candidate = _NUMBERING.sub("", line).strip()
            if not candidate or len(candidate) > MAX_QUERY_CHARS:
                continue
            key = candidate.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append(candidate)
            if len(results) >= 1 + self.count:
                break
        return results


def build_expander(settings: Settings, chat) -> QueryExpander | None:
    """按配置构建扩展器；mock、关闭或无 Key 时返回 None。"""
    if (
        settings.is_mock
        or not settings.query_expansion_enabled
        or settings.query_expansion_count <= 0
        or not settings.dashscope_api_key
    ):
        return None
    return LlmQueryExpander(chat, count=settings.query_expansion_count)
