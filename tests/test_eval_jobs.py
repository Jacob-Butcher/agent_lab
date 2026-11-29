import asyncio

import pytest

from agentlab.eval.jobs import EvalBusy, EvalJobManager


async def _wait(manager, job_id, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = manager.get(job_id)
        if job and job.status in {"done", "error"}:
            return job
        await asyncio.sleep(0.01)
    raise AssertionError("job did not finish")


async def test_job_completes_and_reports_progress():
    manager = EvalJobManager()

    async def runner(job):
        job.message = "half"
        job.progress = 50
        await asyncio.sleep(0.02)
        return {"answer": 42}

    job = await manager.start("generate", runner)
    done = await _wait(manager, job.id)
    assert done.status == "done"
    assert done.progress == 100
    assert done.result == {"answer": 42}
    assert not manager.busy()


async def test_job_error_is_captured():
    manager = EvalJobManager()

    async def runner(job):
        raise RuntimeError("boom")

    job = await manager.start("run", runner)
    done = await _wait(manager, job.id)
    assert done.status == "error"
    assert "boom" in (done.error or "")
    assert not manager.busy()


async def test_busy_rejects_second_job():
    manager = EvalJobManager()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(job):
        started.set()
        await release.wait()
        return {}

    job = await manager.start("fetch", slow)
    await started.wait()
    with pytest.raises(EvalBusy):
        await manager.start("generate", slow)
    release.set()
    await _wait(manager, job.id)


async def test_prune_keeps_only_max_jobs():
    manager = EvalJobManager(max_jobs=2)

    async def runner(job):
        return {"ok": True}

    for _ in range(5):
        job = await manager.start("run", runner)
        await _wait(manager, job.id)

    assert len(manager._jobs) == 2
    assert all(job.status == "done" for job in manager._jobs.values())


async def test_cancel_all_marks_job_cancelled():
    manager = EvalJobManager()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(job):
        started.set()
        await release.wait()
        return {}

    job = await manager.start("fetch", slow)
    await started.wait()
    await manager.cancel_all()
    done = await _wait(manager, job.id)
    assert done.status == "error"
    assert done.error == "cancelled"
    assert not manager.busy()


async def test_cancel_all_before_task_starts_unwedges():
    manager = EvalJobManager()

    async def runner(job):
        return {}

    job = await manager.start("fetch", runner)
    await manager.cancel_all()

    assert not manager.busy()
    assert manager.get(job.id).status == "error"
    assert manager.get(job.id).error == "cancelled"

    job2 = await manager.start("fetch", runner)
    await _wait(manager, job2.id)
    assert job2.status == "done"
