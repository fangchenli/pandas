"""
Running a distributed plan on several processes of this machine.

``LocalWorkers`` keeps a pool of worker processes. Each one runs the ordinary
engine with its share of the threads. The plan is written once, a task is then
two or three numbers (``tasks.py``), and rows are passed through files that
the reader maps into its memory. The coordinator, in the calling process,
never sees the rows of an exchange, only samples and summaries of them, and
the result.
"""

from __future__ import annotations

from concurrent.futures import (
    FIRST_EXCEPTION,
    Future,
    ProcessPoolExecutor,
    wait,
)
from dataclasses import dataclass
from functools import partial
import mmap
import multiprocessing
import os
from pathlib import Path
import pickle
import tempfile
import threading
import time
from typing import (
    TYPE_CHECKING,
    cast,
)

from pandas.lazy.distributed.tasks import (
    Tasks,
    asks,
)
from pandas.lazy.threads import (
    LazyPool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )
    from multiprocessing.context import BaseContext
    from typing import Self

    from pandas import DataFrame
    from pandas.lazy.distributed.plan import (
        DistributedPlan,
        Exchange,
        Stage,
    )
    from pandas.lazy.distributed.summary import Received
    from pandas.lazy.distributed.tasks import (
        Report,
        Stored,
    )

_ALIGNMENT = 64


@dataclass(frozen=True)
class StageRun:
    """How long a stage took on one partition, and the rows it returned."""

    stage: int
    partition: int
    seconds: float
    rows: int


class LocalWorkers:
    """Worker processes on this machine.

    Parameters
    ----------
    n_workers : int
    threads : int, optional
        Threads of the engine in each worker. By default the threads the
        engine would use here, divided among the workers.
    directory : str or Path, optional
        Where the rows that move between workers are written, by default the
        system's directory for temporary files.

    Examples
    --------
    >>> with LocalWorkers(4) as workers:  # doctest: +SKIP
    ...     result = workers.run(plan_distributed(plan))
    """

    def __init__(
        self,
        n_workers: int,
        threads: int | None = None,
        directory: str | Path | None = None,
    ) -> None:
        if n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        self.n_workers = n_workers
        self.threads = threads or max(thread_count() // n_workers, 1)
        self.directory = directory
        # of the last query
        self.stage_runs: list[StageRun] = []
        self.bytes_written = 0
        self._pool = ProcessPoolExecutor(
            n_workers,
            mp_context=_process_context(),
            initializer=_start_worker,
            initargs=(self.threads,),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)

    def run(self, plan: DistributedPlan, n_partitions: int | None = None) -> DataFrame:
        """The result of ``plan``, with ``n_partitions`` partitions, by
        default one for each worker."""
        n = self.n_workers if n_partitions is None else n_partitions
        if n < 1:
            raise ValueError("n_partitions must be at least 1")
        self.stage_runs = []
        with tempfile.TemporaryDirectory(
            prefix="pandas-lazy-", dir=self.directory
        ) as name:
            directory = Path(name)
            _write(directory / _PLAN, (plan, n))
            tasks = Tasks(plan, n, _Files(directory))
            self._run_stages(tasks, directory)
            result = tasks.result()
            self.bytes_written = sum(f.stat().st_size for f in directory.iterdir())
        # the files stay mapped where the result still refers to them
        return result

    def _run_stages(self, tasks: Tasks, directory: Path) -> None:
        """Run every stage once the ones that it reads are done."""
        stages = tasks.plan.stages
        done: dict[int, Future[None]] = {}

        def run(stage: Stage) -> None:
            for read in stage.reads:
                done[read.number].result()
            self._run_stage(tasks, directory, stage)

        # a thread for each, which mostly waits for the workers
        with LazyPool(len(stages), thread_name_prefix="distributed") as pool:
            for stage in stages:
                done[stage.number] = pool.submit(run, stage)
            _results(done.values())

    def _run_stage(self, tasks: Tasks, directory: Path, stage: Stage) -> None:
        partitions = range(tasks.partitions(stage))

        def on_all[T](task: Callable[[int], T]) -> list[T]:
            return _results([self._pool.submit(task, i) for i in partitions])

        self.stage_runs += on_all(partial(_run_stage, directory, stage.number))
        for exchange in filter(asks, tasks.exchanges_of(stage)):
            number = tasks.number(exchange)
            ends = tasks.decide(exchange, on_all(partial(_report, directory, number)))
            if ends is not None:
                on_all(partial(_cut, directory, number, ends))


def _process_context() -> BaseContext:
    """How workers start. Not as a copy of this process, which has threads:
    where possible as copies of a server that has only imported pandas, so
    that not each of them has to."""
    if "forkserver" not in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("spawn")
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload([__name__])
    return context


def _results[T](futures: Iterable[Future[T]]) -> list[T]:
    """The results of ``futures``, or the first error without waiting for
    those not started."""
    futures = list(futures)
    finished, waiting = wait(futures, return_when=FIRST_EXCEPTION)
    for future in waiting:
        future.cancel()
    for future in finished:
        if not future.cancelled() and (error := future.exception()) is not None:
            wait([f for f in waiting if not f.cancelled()])
            raise error
    return [future.result() for future in futures]


# -- in a worker -------------------------------------------------------------

_PLAN = "plan"

# the query this worker last ran a task of
_current: tuple[Path, Tasks] | None = None


def _start_worker(threads: int) -> None:
    import pyarrow as pa

    import pandas as pd

    threading.Thread(target=_end_with_the_caller, daemon=True).start()
    pd.set_option("compute.lazy.threads", threads)
    pa.set_cpu_count(threads)


def _end_with_the_caller() -> None:
    """End this worker when the calling process is gone, also when it was
    killed and could not say so."""
    caller = multiprocessing.parent_process()
    assert caller is not None
    caller.join()
    os._exit(1)


def _tasks(directory: Path) -> Tasks:
    global _current
    if _current is None or _current[0] != directory:
        planned = cast("tuple[DistributedPlan, int]", _read(directory / _PLAN))
        _current = (directory, Tasks(*planned, _Files(directory)))
    return _current[1]


def _run_stage(directory: Path, number: int, partition: int) -> StageRun:
    start = time.perf_counter()
    tasks = _tasks(directory)
    rows = tasks.run_stage(tasks.plan.stages[number - 1], partition)
    return StageRun(number, partition, time.perf_counter() - start, rows)


def _exchange(tasks: Tasks, number: int) -> Exchange:
    return tasks.plan.exchanges[number]


def _report(directory: Path, number: int, partition: int) -> Report:
    tasks = _tasks(directory)
    return tasks.report(_exchange(tasks, number), partition)


def _cut(directory: Path, number: int, ends: DataFrame, partition: int) -> None:
    tasks = _tasks(directory)
    tasks.cut(_exchange(tasks, number), partition, ends)


# -- files -------------------------------------------------------------------


class _Files:
    """Rows in the files of a directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def put(self, name: str, value: Stored | Received) -> None:
        _write(self.directory / name, value)

    def get(self, name: str) -> Stored | Received:
        return cast("Stored | Received", _read(self.directory / name))


def _write(path: Path, value: object) -> None:
    """Pickle ``value`` with the arrays in it beside the pickle, so that a
    reader can use them where they are in the file."""
    buffers: list[pickle.PickleBuffer] = []
    pickled = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
    parts = [memoryview(pickled), *(buffer.raw() for buffer in buffers)]
    sizes = pickle.dumps([part.nbytes for part in parts])
    with open(path, "wb") as file:
        file.write(len(sizes).to_bytes(8, "little"))
        file.write(sizes)
        for part in parts:
            file.write(bytes(-file.tell() % _ALIGNMENT))
            file.write(part)


def _read(path: Path) -> object:
    with open(path, "rb") as file:
        # changes stay in this process: a kernel may want to write
        mapped = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY))
    at = 8 + int.from_bytes(mapped[:8], "little")
    parts = []
    for size in pickle.loads(mapped[8:at]):
        at += -at % _ALIGNMENT
        parts.append(mapped[at : at + size])
        at += size
    return pickle.loads(parts[0], buffers=parts[1:])
