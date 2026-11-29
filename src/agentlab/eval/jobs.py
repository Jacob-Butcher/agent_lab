import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

logger = logging.getLogger(__name__)


class EvalBusy(Exception):
    """Another evaluation job is already running."""


@dataclass
class EvalJob:
    id: str
    kind: str
    status: Literal["queued", "running", "done", "error"] = "queued"
    progress: int = 0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
        }


JobRunner = Callable[[EvalJob], Awaitable[dict[str, Any]]]


class EvalJobManager:
    def __init__(self, max_jobs: int = 50) -> None:
        self._jobs: dict[str, EvalJob] = {}
        self._busy: str | None = None
        self._lock = asyncio.Lock()
        self._max_jobs = max_jobs
        self._tasks: set[asyncio.Task] = set()

    def get(self, job_id: str) -> EvalJob | None:
        return self._jobs.get(job_id)

    def busy(self) -> bool:
        return self._busy is not None

    def active_job(self) -> str | None:
        return self._busy

    async def start(self, kind: str, runner: JobRunner) -> EvalJob:
        async with self._lock:
            if self._busy is not None:
                raise EvalBusy("已有评测任务在运行")
            job = EvalJob(id=uuid4().hex[:12], kind=kind)
            self._jobs[job.id] = job
            self._busy = job.id
            task = asyncio.create_task(self._run(job, runner))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return job

    async def _run(self, job: EvalJob, runner: JobRunner) -> None:
        job.status = "running"
        try:
            job.result = await runner(job)
            job.status = "done"
            job.progress = 100
            job.message = "完成"
        except asyncio.CancelledError:
            job.status = "error"
            job.error = "cancelled"
            job.message = "已取消"
            raise
        except Exception as exc:
            logger.warning("eval job %s failed: %s", job.id, exc, exc_info=True)
            job.status = "error"
            job.error = str(exc)[:500]
            job.message = "失败"
        finally:
            async with self._lock:
                if self._busy == job.id:
                    self._busy = None
                self._prune()

    async def cancel_all(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        async with self._lock:
            for job in self._jobs.values():
                if job.status in {"queued", "running"}:
                    job.status = "error"
                    job.error = "cancelled"
                    job.message = "已取消"
            self._busy = None
            self._prune()

    def _prune(self) -> None:
        if len(self._jobs) <= self._max_jobs:
            return
        finished = [
            job for job in self._jobs.values() if job.status in {"done", "error"}
        ]
        for job in finished[: len(self._jobs) - self._max_jobs]:
            self._jobs.pop(job.id, None)
