from __future__ import annotations

import time
import uuid
from pathlib import Path

import pytest

from airflow.executors.thread_executor import ThreadExecutor, _execute_work_thread
from airflow.executors.workloads import BundleInfo, ExecuteTask, TaskInstance
from airflow.utils.state import TaskInstanceState


def _make_execute_task(task_id: str) -> ExecuteTask:
    ti = TaskInstance(
        id=uuid.uuid4(),
        dag_version_id=uuid.uuid4(),
        task_id=task_id,
        dag_id="dag",
        run_id="run",
        try_number=1,
        map_index=-1,
        pool_slots=1,
        queue="default",
        priority_weight=1,
    )
    return ExecuteTask(
        ti=ti,
        dag_rel_path=Path("dags/dag.py"),
        token="x",
        log_path=f"logs/{task_id}.log",
        bundle_info=BundleInfo(name="bundle", version="v1"),
    )


@pytest.fixture(autouse=True)
def patch_worker(monkeypatch):
    calls = {"count": 0}

    def fake_runner(workload: ExecuteTask):
        if workload.ti.task_id.startswith("slow"):
            time.sleep(0.2)
        calls["count"] += 1

    monkeypatch.setattr("airflow.executors.thread_executor._execute_work_thread", fake_runner)
    return calls


def test_executes_tasks_in_parallel(patch_worker):
    ex = ThreadExecutor(parallelism=3)
    ex.start()
    items = [_make_execute_task(f"t{i}") for i in range(6)]
    ex._process_workloads(items)

    deadline = time.time() + 5
    while patch_worker["count"] < len(items) and time.time() < deadline:
        ex.sync()
        time.sleep(0.05)

    events = ex.get_event_buffer()
    assert len(events) == len(items)
    assert all(state in (TaskInstanceState.SUCCESS, TaskInstanceState.FAILED) for state, _ in events.values())
    ex.end()


def test_exception_marks_failed(monkeypatch):
    def failing(workload: ExecuteTask):
        raise RuntimeError("boom")

    monkeypatch.setattr("airflow.executors.thread_executor._execute_work_thread", failing)

    ex = ThreadExecutor(parallelism=2)
    ex.start()
    ex._process_workloads([_make_execute_task("err")])

    deadline = time.time() + 3
    while not ex.get_event_buffer() and time.time() < deadline:
        ex.sync()
        time.sleep(0.05)

    events = ex.get_event_buffer()
    assert len(events) == 1
    state, info = next(iter(events.values()))
    assert state == TaskInstanceState.FAILED
    assert isinstance(info, RuntimeError)
    ex.end()


def test_end_waits_for_running():
    ex = ThreadExecutor(parallelism=1)
    ex.start()
    ex._process_workloads([_make_execute_task("slow")])
    start = time.time()
    ex.end()
    assert time.time() - start >= 0.15


def test_terminate_cancels_pending(monkeypatch):
    def slow(workload: ExecuteTask):
        time.sleep(1.0)

    monkeypatch.setattr("airflow.executors.thread_executor._execute_work_thread", slow)
    ex = ThreadExecutor(parallelism=1)
    ex.start()
    ex._process_workloads([_make_execute_task(f"t{i}") for i in range(4)])
    time.sleep(0.05)
    ex.terminate()
    assert ex._pool is None
    assert not ex._futures


def test_revoke_task_removes_from_queue():
    ex = ThreadExecutor(parallelism=2)
    ex.start()
    wl = _make_execute_task("t")
    ex.queued_tasks[wl.ti.key] = wl

    class _MockTI:
        key = wl.ti.key

    ex.revoke_task(ti=_MockTI())
    assert wl.ti.key not in ex.queued_tasks
    ex.end()

