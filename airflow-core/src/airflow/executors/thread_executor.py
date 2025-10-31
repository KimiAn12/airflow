"""
ThreadExecutor.

ThreadExecutor executes tasks locally in parallel using a thread pool.
This executor is designed for lightweight, I/O-bound tasks (such as SSHOperator)
where the memory overhead of spawning multiple processes (as LocalExecutor does)
is prohibitive.

Unlike LocalExecutor which spawns one process per task (~100-200MB per idle
worker), ThreadExecutor uses threads within a single Python process, dramatically
reducing memory usage while still allowing concurrent execution.

Design choices:
- Uses concurrent.futures.ThreadPoolExecutor for thread management
- Tasks execute via the same supervisor path as LocalExecutor for compatibility
- Respects Airflow's parallelism configuration
- Handles all task states (queued, running, success, failed) correctly
- max_active_tasks_per_dag is enforced by the scheduler, not the executor

Limitations:
- Python's GIL limits true CPU parallelism; best for I/O-bound tasks
- Threads share memory space; isolation is lower than processes

.. seealso::
    For more information on how the ThreadExecutor works, take a look at the guide:
    :ref:`executor:ThreadExecutor`
"""

from __future__ import annotations

import concurrent.futures
import logging
from typing import TYPE_CHECKING

from airflow.executors import workloads
from airflow.executors.base_executor import PARALLELISM, BaseExecutor
from airflow.utils.state import TaskInstanceState

if TYPE_CHECKING:
    from concurrent.futures import Future


log = logging.getLogger(__name__)


def _execute_work_thread(workload: workloads.ExecuteTask) -> None:
    """
    Execute a workload in-thread using the standard Task SDK supervisor.

    This function runs in a worker thread and executes the task using the same
    supervisor mechanism as LocalExecutor, ensuring compatibility with Airflow's
    task execution model.
    """
    from airflow.configuration import conf
    from airflow.sdk.execution_time.supervisor import supervise

    base_url = conf.get("api", "base_url", fallback="/")
    if base_url.startswith("/"):
        base_url = f"http://localhost:8080{base_url}"
    default_execution_api_server = f"{base_url.rstrip('/')}/execution/"

    supervise(
        ti=workload.ti,  # type: ignore[arg-type]
        dag_rel_path=workload.dag_rel_path,
        bundle_info=workload.bundle_info,
        token=workload.token,
        server=conf.get("core", "execution_api_server_url", fallback=default_execution_api_server),
        log_path=workload.log_path,
    )


class ThreadExecutor(BaseExecutor):
    """
    ThreadExecutor executes tasks locally in parallel using a thread pool.

    This executor is optimized for lightweight, I/O-bound tasks where memory
    efficiency is important. It uses Python's ThreadPoolExecutor to manage
    worker threads, all running within a single process.

    The executor respects Airflow's parallelism setting, which controls the
    maximum number of concurrent threads. The scheduler handles enforcement
    of max_active_tasks_per_dag, so the executor does not need to track this.
    """

    is_local: bool = True
    serve_logs: bool = True

    def __init__(self, parallelism: int = PARALLELISM, **kwargs) -> None:
        super().__init__(parallelism=parallelism, **kwargs)
        if self.parallelism < 0:
            raise ValueError("parallelism must be greater than or equal to 0")
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._futures: dict[Future[None], workloads.ExecuteTask] = {}

    def start(self) -> None:
        """Start the executor and create the thread pool."""
        log.info("Starting ThreadExecutor with parallelism=%d", self.parallelism)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.parallelism)
        self._futures = {}

    def _submit(self, workload: workloads.ExecuteTask) -> Future[None]:
        if self._pool is None:
            raise RuntimeError("Executor not started. Call start() first.")

        key = workload.ti.key

        def run() -> None:
            try:
                self.running.add(key)
                self.running_state(key)
                _execute_work_thread(workload)
                self.change_state(key, TaskInstanceState.SUCCESS)
            except Exception as e:
                log.exception("Task %s failed in ThreadExecutor", key)
                self.change_state(key, TaskInstanceState.FAILED, info=e)
            finally:
                if key in self.running:
                    self.running.remove(key)

        return self._pool.submit(run)

    def _process_workloads(self, items: list[workloads.All]) -> None:
        for item in items:
            if not isinstance(item, workloads.ExecuteTask):
                raise ValueError(f"ThreadExecutor cannot handle workload type {type(item)}")
            fut = self._submit(item)
            del self.queued_tasks[item.ti.key]
            self._futures[fut] = item

    def sync(self) -> None:
        done = [f for f in self._futures.keys() if f.done()]
        for f in done:
            wl = self._futures.pop(f, None)
            try:
                f.result()
            except Exception as e:  # already handled in run wrapper
                if wl is not None:
                    log.debug("Task %s completed with exception: %s", wl.ti.key, e)

    def end(self) -> None:
        log.info(
            "Shutting down ThreadExecutor; waiting for running tasks to finish. Signal again if you don't want to wait."
        )
        for f in list(self._futures.keys()):
            try:
                f.result()
            except Exception:
                pass
            finally:
                self._futures.pop(f, None)
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        log.info("ThreadExecutor shutdown complete")

    def terminate(self) -> None:
        log.info("Terminating ThreadExecutor")
        if self._pool is None:
            return
        for f in list(self._futures.keys()):
            if f.cancel():
                self._futures.pop(f, None)
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._pool = None
        self._futures.clear()

    def revoke_task(self, *, ti) -> None:
        key = getattr(ti, "key", getattr(ti, "id", None))
        if key is None:
            log.warning("Cannot revoke task: no key found")
            return
        self.queued_tasks.pop(key, None)
        for f, wl in list(self._futures.items()):
            if getattr(wl.ti, "key", None) == key:
                if f.cancel():
                    self._futures.pop(f, None)
                    log.info("Cancelled pending task %s", key)
                else:
                    log.info("Task %s is already running, cannot cancel", key)
                return

