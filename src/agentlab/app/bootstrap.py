"""运行时后端装配：向量库与会话记忆。"""

import asyncio

from psycopg_pool import AsyncConnectionPool
from redis.asyncio import Redis

from agentlab.core.config import Settings
from agentlab.core.memory import InMemorySessionMemory, RedisSessionMemory, SessionMemory
from agentlab.core.trace_links import (
    InMemoryTraceLinkStore,
    RedisTraceLinkStore,
    TraceLinkStore,
)
from agentlab.rag.store import ChunkStore, InMemoryChunkStore, PGChunkStore


async def wait_for(check, timeout: float = 60.0, interval: float = 2.0) -> None:
    """轮询依赖是否就绪；超时后抛出 TimeoutError。

    容器/数据库等依赖启动有延迟，启动阶段需要反复探测而不是假定立即可用。
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            if await check():
                return
        except Exception:
            pass
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("dependency did not become ready in time")
        await asyncio.sleep(interval)


async def pg_ping(pool: AsyncConnectionPool) -> bool:
    """对连接池执行一次 SELECT 1 探活。"""
    async with pool.connection() as conn:
        await conn.execute("SELECT 1")
    return True


async def build_backends(
    settings: Settings,
) -> tuple[ChunkStore, SessionMemory, TraceLinkStore]:
    """按配置装配向量库、会话记忆与反馈链路映射，返回 (store, memory, trace_links)。"""
    # mock 或显式 memory 后端时全部走内存，便于测试与本地运行。
    if settings.is_mock or settings.store_backend == "memory":
        store: ChunkStore = InMemoryChunkStore()
        memory: SessionMemory = InMemorySessionMemory(
            max_messages=settings.max_history_messages,
            retain_messages=settings.memory_retain_messages,
        )
        trace_links: TraceLinkStore = InMemoryTraceLinkStore()
    else:
        pool = AsyncConnectionPool(
            settings.postgres_dsn,
            open=False,
            min_size=1,
            max_size=5,
            kwargs={"autocommit": True},
        )
        await pool.open()
        # 等待 Postgres 真正就绪，再进行迁移与维度校验。
        await wait_for(lambda: pg_ping(pool))
        pg_store = PGChunkStore(pool, settings.embedding_dim)
        await pg_store.migrate()
        await pg_store.validate_dim(settings.embedding_dim)
        store = pg_store

        if settings.memory_backend == "redis":
            redis = Redis.from_url(settings.redis_url, decode_responses=True)
            redis_memory = RedisSessionMemory(
                redis,
                max_messages=settings.max_history_messages,
                ttl_seconds=settings.session_ttl_seconds,
                retain_messages=settings.memory_retain_messages,
            )
            await wait_for(redis_memory.health)
            memory = redis_memory
            # 单独建连接保存反馈映射：与记忆 TTL 解耦，且多实例共享。
            link_redis = Redis.from_url(settings.redis_url, decode_responses=True)
            redis_links = RedisTraceLinkStore(
                link_redis, ttl_seconds=settings.feedback_link_ttl_seconds
            )
            await wait_for(redis_links.health)
            trace_links = redis_links
        else:
            memory = InMemorySessionMemory(
                max_messages=settings.max_history_messages,
                retain_messages=settings.memory_retain_messages,
            )
            trace_links = InMemoryTraceLinkStore()

    return store, memory, trace_links
