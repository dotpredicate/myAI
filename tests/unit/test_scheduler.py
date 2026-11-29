import asyncio
import unittest

from backend.scheduler import Scheduler


class TestScheduler(unittest.IsolatedAsyncioTestCase):

    async def test_jobs_run_concurrently(self):
        scheduler = Scheduler()
        second_started = asyncio.Event()

        async def first() -> None:
            await asyncio.wait_for(second_started.wait(), 1)

        async def second() -> None:
            second_started.set()

        jobs = [scheduler.schedule(first), scheduler.schedule(second)]
        await asyncio.wait_for(
            asyncio.gather(*(job.task for job in jobs if job.task is not None)),
            2,
        )
        await scheduler.shutdown()

    async def test_a_delayed_job_runs(self):
        scheduler = Scheduler()
        ran = asyncio.Event()

        async def run() -> None:
            ran.set()

        job = scheduler.schedule(run, delay=0.02)
        if job.task is not None:
            await asyncio.wait_for(job.task, 2)
        self.assertTrue(ran.is_set())
        await scheduler.shutdown()

    async def test_a_job_can_be_delayed_and_cancelled(self):
        scheduler = Scheduler()
        started = asyncio.Event()

        async def run() -> None:
            started.set()

        job = scheduler.schedule(run, delay=30)
        await asyncio.sleep(0.01)
        self.assertFalse(started.is_set())

        job.cancel()
        self.assertTrue(job.cancelled)
        if job.task is not None:
            with self.assertRaises(asyncio.CancelledError):
                await job.task
        await scheduler.shutdown()

    async def test_shutdown_cancels_live_jobs(self):
        scheduler = Scheduler()
        release = asyncio.Event()
        started = asyncio.Event()

        async def wait_forever() -> None:
            started.set()
            await release.wait()

        scheduler.schedule(wait_forever)
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.wait_for(scheduler.shutdown(), 2)
        release.set()
