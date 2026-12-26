"""Run independent simulation tasks in fresh processes with bounded parallelism."""

import multiprocessing as mp
from multiprocessing.connection import wait
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import traceback


def run_logged_task(task, simulate):
    """Save a worker's progress and traceback without retaining stale success."""
    directory = Path(task["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metadata.json").unlink(missing_ok=True)
    with (directory / "run.log").open("w", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                return simulate(task, directory)
            except BaseException:
                traceback.print_exc()
                raise


def run_parallel_tasks(worker, tasks, *, max_parallel=32, on_event=None):
    """Launch worker(task) once per process, propagating child failures.

    Fresh spawn processes isolate simulator globals and configuration for every
    task. Completed processes release their slot immediately; slower cases
    do not block the next task. No simulator state crosses a process boundary.
    """
    tasks = list(tasks)
    if max_parallel is None:
        max_parallel = max(1, len(tasks))
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or max_parallel < 1:
        raise ValueError("max_parallel must be a positive integer.")
    context = mp.get_context("spawn")
    tasks = iter(enumerate(tasks))
    processes = {}
    exhausted = False
    try:
        while processes or not exhausted:
            while len(processes) < max_parallel and not exhausted:
                try:
                    index, task = next(tasks)
                except StopIteration:
                    exhausted = True
                    break
                name = task.get("name", f"experiment.{index}")
                process = context.Process(target=worker, args=(task,), name=name)
                process.start()
                processes[process] = task
                if on_event is not None:
                    on_event(task, "running", process.pid, None)
            if not processes:
                break
            by_sentinel = {process.sentinel: process for process in processes}
            for sentinel in wait(tuple(by_sentinel)):
                process = by_sentinel[sentinel]
                process.join()
                task = processes.pop(process)
                name, exitcode = process.name, process.exitcode
                if on_event is not None:
                    on_event(task, "completed" if exitcode == 0 else "failed", process.pid, exitcode)
                process.close()
                if exitcode != 0:
                    raise RuntimeError(f"Experiment process failed: {name} (exitcode={exitcode})")
                print(f"Completed {name}", flush=True)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process, task in processes.items():
            process.join()
            if on_event is not None:
                status = "completed" if process.exitcode == 0 else "terminated" if process.exitcode < 0 else "failed"
                on_event(task, status, process.pid, process.exitcode)
            process.close()
