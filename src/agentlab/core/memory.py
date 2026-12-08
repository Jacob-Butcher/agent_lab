"""会话记忆后端：定义统一协议，并提供内存与 Redis 两种实现。"""

import hashlib
import json
import time
from collections import defaultdict, deque
from typing import Protocol

from redis.asyncio import Redis

from agentlab.core.models import Message

# 认证关闭（本地演示/测试）时使用的归属；认证开启时由 Principal.subject 覆盖。
ANONYMOUS_OWNER = "anonymous"


def _owner_hash(owner: str) -> str:
    """把 owner 压成固定长度 key 片段，避免 sub 中的分隔符污染 Redis key。"""
    return hashlib.sha256(owner.encode("utf-8")).hexdigest()[:32]


def _key(owner: str, session_id: str, suffix: str) -> str:
    return f"session:{_owner_hash(owner)}:{session_id}:{suffix}"


class SessionMemory(Protocol):
    """会话记忆统一协议：按 owner + session 读取/追加消息并维护滚动摘要。"""

    async def load(
        self, session_id: str, limit: int, *, owner: str = ANONYMOUS_OWNER
    ) -> list[Message]: ...

    async def load_all(self, session_id: str, *, owner: str = ANONYMOUS_OWNER) -> list[Message]: ...

    async def append(
        self,
        session_id: str,
        user: str,
        assistant: str,
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> None: ...

    async def get_summary(self, session_id: str, *, owner: str = ANONYMOUS_OWNER) -> str: ...

    async def apply_summary(
        self,
        session_id: str,
        summary: str,
        *,
        keep: int,
        owner: str = ANONYMOUS_OWNER,
    ) -> None: ...

    async def health(self) -> bool: ...

    async def close(self) -> None: ...


class InMemorySessionMemory:
    """进程内记忆，仅用于测试与无 Redis 的本地演示。"""

    def __init__(self, max_messages: int = 12, *, retain_messages: int | None = None) -> None:
        self.max_messages = max_messages
        self.retain_messages = retain_messages or max_messages * 2
        if self.retain_messages <= 0:
            raise ValueError("retain_messages must be positive")
        self._data: dict[tuple[str, str], deque[Message]] = defaultdict(
            lambda: deque(maxlen=self.retain_messages)
        )
        self._summaries: dict[tuple[str, str], str] = {}

    async def load(
        self, session_id: str, limit: int, *, owner: str = ANONYMOUS_OWNER
    ) -> list[Message]:
        messages = list(self._data.get((owner, session_id), ()))
        return messages if limit <= 0 else messages[-limit:]

    async def load_all(self, session_id: str, *, owner: str = ANONYMOUS_OWNER) -> list[Message]:
        return list(self._data.get((owner, session_id), ()))

    async def append(
        self,
        session_id: str,
        user: str,
        assistant: str,
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> None:
        now = time.time()
        entry = self._data[(owner, session_id)]
        entry.append(Message("user", user, now))
        entry.append(Message("assistant", assistant, now))

    async def get_summary(self, session_id: str, *, owner: str = ANONYMOUS_OWNER) -> str:
        return self._summaries.get((owner, session_id), "")

    async def apply_summary(
        self,
        session_id: str,
        summary: str,
        *,
        keep: int,
        owner: str = ANONYMOUS_OWNER,
    ) -> None:
        key = (owner, session_id)
        self._summaries[key] = summary
        entry = self._data.get(key)
        if entry is None:
            return
        # 先保存摘要再裁剪；调用方只在摘要成功后调用本方法。
        while len(entry) > keep:
            entry.popleft()

    async def health(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class RedisSessionMemory:
    """基于 Redis List 的会话记忆，按 TTL 过期并裁剪历史长度。"""

    def __init__(
        self,
        redis: Redis,
        max_messages: int = 12,
        ttl_seconds: int = 86400,
        *,
        retain_messages: int | None = None,
    ) -> None:
        self.redis = redis
        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds
        self.retain_messages = retain_messages or max_messages * 2
        if self.retain_messages <= 0:
            raise ValueError("retain_messages must be positive")

    @staticmethod
    def _messages_key(owner: str, session_id: str) -> str:
        return _key(owner, session_id, "messages")

    @staticmethod
    def _summary_key(owner: str, session_id: str) -> str:
        return _key(owner, session_id, "summary")

    async def load(
        self, session_id: str, limit: int, *, owner: str = ANONYMOUS_OWNER
    ) -> list[Message]:
        key = self._messages_key(owner, session_id)
        raw = (
            await self.redis.lrange(key, 0, -1)
            if limit <= 0
            else await self.redis.lrange(key, -limit, -1)
        )
        return [Message(**json.loads(item)) for item in raw]

    async def load_all(self, session_id: str, *, owner: str = ANONYMOUS_OWNER) -> list[Message]:
        raw = await self.redis.lrange(self._messages_key(owner, session_id), 0, -1)
        return [Message(**json.loads(item)) for item in raw]

    async def append(
        self,
        session_id: str,
        user: str,
        assistant: str,
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> None:
        now = time.time()
        key = self._messages_key(owner, session_id)
        summary_key = self._summary_key(owner, session_id)
        items = [
            json.dumps({"role": "user", "content": user, "ts": now}),
            json.dumps({"role": "assistant", "content": assistant, "ts": now}),
        ]
        # 追加、裁剪与过期放在同一事务，避免只追加不裁剪把 List 越撑越大；
        # 同时刷新摘要 TTL，避免摘要比消息更早过期。
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *items)
            pipe.ltrim(key, -self.retain_messages, -1)
            pipe.expire(key, self.ttl_seconds)
            pipe.expire(summary_key, self.ttl_seconds)
            await pipe.execute()

    async def get_summary(self, session_id: str, *, owner: str = ANONYMOUS_OWNER) -> str:
        value = await self.redis.get(self._summary_key(owner, session_id))
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value or ""

    async def apply_summary(
        self,
        session_id: str,
        summary: str,
        *,
        keep: int,
        owner: str = ANONYMOUS_OWNER,
    ) -> None:
        messages_key = self._messages_key(owner, session_id)
        summary_key = self._summary_key(owner, session_id)
        # 摘要写入、TTL 刷新与旧消息裁剪必须原子完成，避免摘要成功但消息未裁剪。
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(summary_key, summary)
            pipe.expire(summary_key, self.ttl_seconds)
            if keep <= 0:
                pipe.delete(messages_key)
            else:
                pipe.ltrim(messages_key, -keep, -1)
                pipe.expire(messages_key, self.ttl_seconds)
            await pipe.execute()

    async def health(self) -> bool:
        try:
            return bool(await self.redis.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self.redis.aclose()
