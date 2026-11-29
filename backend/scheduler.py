"""A small in-memory scheduler for background jobs.

Jobs run concurrently and the scheduler does not limit how many run at once.
It only keeps track of the tasks so application shutdown can cancel them; it
deliberately stores nothing on disk. Generation retry policy lives with the
generation code, not here.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from backend.log_config import get_logger

logger = get_logger(__name__)

JobFunction = Callable[[], Awaitable[None]]


@dataclass(eq=False)
class ScheduledJob:
    name: str
    function: JobFunction
    delay: float = 0.0
    task: Optional[asyncio.Task[None]] = field(default=None, repr=False)
    cancelled: bool = False

    def cancel(self) -> None:
        self.cancelled = True
        if self.task is not None and not self.task.done():
            self.task.cancel()


class Scheduler:
    """Schedule coroutine functions now or after a delay, then forget them."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[None]] = set()

    def schedule(
        self,
        function: JobFunction,
        *,
        delay: float = 0.0,
        name: str = 'job',
    ) -> ScheduledJob:
        job = ScheduledJob(name=name, function=function, delay=delay)
        task = asyncio.create_task(self._run(job), name=name)
        job.task = task
        self._tasks.add(task)
        task.add_done_callback(self._forget)
        return job

    def _forget(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("Scheduled job %s failed", task.get_name(), exc_info=error)

    async def _run(self, job: ScheduledJob) -> None:
        try:
            if job.delay > 0:
                await asyncio.sleep(job.delay)
            await job.function()
        except asyncio.CancelledError:
            job.cancelled = True
            raise

    async def shutdown(self) -> None:
        """Cancel every live job and wait for it to stop."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()


scheduler = Scheduler()
