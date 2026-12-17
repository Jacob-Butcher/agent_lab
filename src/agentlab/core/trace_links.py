"""反馈链路存储：按 owner 隔离保存 request_id 到 Langfuse trace_id 的短期映射。

聊天请求完成前写入映射，反馈接口凭 request_id 反查 trace 并写入 Langfuse score；
映射只在需要反馈的时间窗内有效，Redis 实现带 TTL，内存实现仅用于测试与本地演示。
"""

import hashlib
from collections import OrderedDict
from typing import Protocol

from redis.asyncio import Redis


class TraceLinkStore(Protocol):
    """request_id → trace_id 映射存储协议。"""

    async def put(self, owner: str, request_id: str, trace_id: str) -> None: ...

    async def get(self, owner: str, request_id: str) -> str | None: ...

    async def health(self) -> bool: ...

    async def close(self) -> None: ...


def _key(owner: str, request_id: str) -> str:
    owner_hash = hashlib.sha256(owner.encode("utf-8")).hexdigest()[:32]
    return f"feedback:{owner_hash}:{request_id}"


class InMemoryTraceLinkStore:
    """进程内映射，超过上限时淘汰最旧条目；仅用于测试与无 Redis 模式。"""

    def __init__(self, max_entries: int = 1000) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._links: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._max_entries = max_entries

    async def put(self, owner: str, request_id: str, trace_id: str) -> None:
        key = (owner, request_id)
        if key in self._links:
            self._links.move_to_end(key)
        self._links[key] = trace_id
        while len(self._links) > self._max_entries:
            self._links.popitem(last=False)

    async def get(self, owner: str, request_id: str) -> str | None:
        return self._links.get((owner, request_id))

    async def health(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class RedisTraceLinkStore:
    """基于 Redis 的映射，按 TTL 过期，多实例共享。"""

    def __init__(self, redis: Redis, ttl_seconds: int = 86400) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.redis = redis
        self.ttl_seconds = ttl_seconds

    async def put(self, owner: str, request_id: str, trace_id: str) -> None:
        await self.redis.set(_key(owner, request_id), trace_id, ex=self.ttl_seconds)

    async def get(self, owner: str, request_id: str) -> str | None:
        value = await self.redis.get(_key(owner, request_id))
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value or None

    async def health(self) -> bool:
        try:
            return bool(await self.redis.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self.redis.aclose()
