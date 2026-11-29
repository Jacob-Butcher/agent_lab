import asyncio
import logging
import re
from typing import Protocol

from agentlab.config import Settings

logger = logging.getLogger(__name__)

EXPANSION_TIMEOUT_SECONDS = 10.0
MAX_QUERY_CHARS = 200
_NUMBERING = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s*")

PROMPT = (
    "你是检索查询扩展助手。请针对用户问题生成 {count} 条用于知识库检索的查询，"
    "覆盖同义表达、英文缩写、相关术语。每行一条，不加编号，不加解释。"
)


class QueryExpander(Protocol):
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
    if (
        settings.is_mock
        or not settings.query_expansion_enabled
        or settings.query_expansion_count <= 0
        or not settings.dashscope_api_key
    ):
        return None
    return LlmQueryExpander(chat, count=settings.query_expansion_count)
