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
import io
import mmap
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import tempfile
import threading
from typing import (
    TYPE_CHECKING,
    cast,
)
import weakref

import pyarrow as pa

import pandas as pd
from pandas import DataFrame
from pandas.lazy.backends.budget import (
    budget_setting,
    share_budget,
)
from pandas.lazy.distributed.kept import (
    Kept,
    kept_names,
)
from pandas.lazy.distributed.run import Run
from pandas.lazy.distributed.tasks import (
    StageRun,
    Tasks,
)
from pandas.lazy.threads import (
    LazyPool,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )
    from multiprocessing.context import BaseContext
    from typing import Self

    from pandas.lazy.distributed.output import (
        Output,
        Written,
    )
    from pandas.lazy.distributed.placement import Placement
    from pandas.lazy.distributed.plan import DistributedPlan
    from pandas.lazy.distributed.stored import (
        Store,
        Stored,
        Value,
    )
    from pandas.lazy.types import Schema

_ALIGNMENT = 64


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
    n_partitions : int, optional
        Into how many parts the rows of a query are divided, by default one
        for each worker. More of them need less memory at a time.
    memory_budget : int or str, optional
        The memory that the operators in all workers together may hold, in
        bytes or as a size such as ``"8GB"``. By default the option
        ``compute.lazy.memory_budget``, or 60% of the memory free when a stage
        starts. Past its share a worker goes on with temporary files.

    Examples
    --------
    >>> with LocalWorkers(4) as workers:  # doctest: +SKIP
    ...     result = (
    ...         scan("data/*.parquet").group_by("k").agg(...).collect(workers=workers)
    ...     )
    """

    def __init__(
        self,
        n_workers: int,
        threads: int | None = None,
        directory: str | Path | None = None,
        n_partitions: int | None = None,
        memory_budget: float | str | None = None,
    ) -> None:
        if n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        self.n_workers = n_workers
        self.threads = threads or max(thread_count() // n_workers, 1)
        self.directory = directory
        self.n_partitions = n_workers if n_partitions is None else n_partitions
        # of the last query
        self.stage_runs: list[StageRun] = []
        self.bytes_written = 0
        self.last_plan: DistributedPlan | None = None
        self._closed = False
        self._pool = ProcessPoolExecutor(
            n_workers,
            mp_context=_process_context(),
            initializer=_start_worker,
            initargs=(
                self.threads,
                n_workers,
                budget_setting(memory_budget),
                pd.get_option("compute.lazy.spill_dir"),
            ),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(cancel_futures=True)

    def steady(self) -> LocalWorkers:
        """These workers: they always divide a query into as many parts."""
        return self

    def run(
        self,
        plan: DistributedPlan,
        n_partitions: int | None = None,
        adapt: bool = True,
    ) -> DataFrame:
        """The result of ``plan``.

        Parameters
        ----------
        plan : DistributedPlan
        n_partitions : int, optional
            By default ``n_partitions`` of the workers.
        adapt : bool, default True
            Plan again after each stage, with the number of its rows.
        """
        return self._run(plan, n_partitions, lambda run: run.result(adapt))

    def keep(self, plan: DistributedPlan) -> DataFrame | Kept:
        """The result of ``plan``, in files if it is on several workers. Later
        queries read them, and they are removed when nothing refers to it."""
        return self._run(plan, None, Run.kept)

    def write(self, plan: DistributedPlan, output: Output) -> list[Written]:
        """Write the result of ``plan``, each task the rows it has."""
        return self._run(plan, None, lambda run: run.written(output))

    def _run[T](
        self,
        plan: DistributedPlan,
        n_partitions: int | None,
        finish: Callable[[Run], T],
    ) -> T:
        if self._closed:
            raise RuntimeError(
                "These workers are closed; start new ones with LocalWorkers(...)"
            )
        n = self.n_partitions if n_partitions is None else n_partitions
        with (
            tempfile.TemporaryDirectory(prefix="pandas-lazy-", dir=self.directory) as d,
            # these threads mostly wait for the workers
            LazyPool(thread_name_prefix="distributed") as threads,
        ):
            directory = Path(d)
            on_workers = _OnWorkers(directory, self._pool, threads)
            run = Run(plan, n, on_workers)
            result = finish(run)
            self.stage_runs = run.stage_runs
            self.last_plan = run.plan
            left = sum(f.stat().st_size for f in directory.iterdir())
            self.bytes_written = on_workers.files.dropped_bytes + left
        # the files stay mapped where the result still refers to them
        return result


class _OnWorkers:
    """The tasks of one query on the processes of ``workers``."""

    def __init__(
        self, directory: Path, workers: ProcessPoolExecutor, threads: LazyPool
    ) -> None:
        self.files = _Files(directory)
        self.store: Store = self.files
        self._directory = directory
        self._workers = workers
        self._threads = threads
        # frames in the query, by identity, which are written once
        self._frames: dict[int, str] = {}

    def planned(self, tasks: Tasks) -> None:
        path = self._directory / f"plan-{tasks.version}"
        _write(path, (tasks.plan, tasks.n), self._frames)

    def on_all(
        self,
        tasks: Tasks,
        task: str,
        args: tuple[object, ...],
        partitions: Sequence[int],
    ) -> list[object]:
        work = (self._directory, tasks.version, task, args)
        return _results([self._workers.submit(_run_task, *work, i) for i in partitions])

    def beside(self, work: Callable[[], int]) -> Future[int]:
        return self._threads.submit(work)

    def bring(self, kept: Kept) -> None:
        pass  # their names are paths

    def keep(
        self, names: list[str], placement: Placement, schema: Schema, n: int
    ) -> Kept:
        directory = Path(
            tempfile.mkdtemp(prefix="pandas-lazy-kept-", dir=self._directory.parent)
        )
        paths = [str(directory / name) for name in kept_names(len(names))]
        for name, path in zip(names, paths, strict=True):
            (self._directory / name).rename(path)
        kept = Kept(
            paths, placement, schema, n, held=None, get=_read_rows, runtime=type(self)
        )
        weakref.finalize(kept, shutil.rmtree, directory, ignore_errors=True)
        return kept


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

# the query this worker last ran a task of
_current: tuple[Path, Tasks] | None = None


def _start_worker(
    threads: int, n_workers: int, memory: float | str | None, spill_dir: str | None
) -> None:
    threading.Thread(target=_end_with_the_caller, daemon=True).start()
    pd.set_option("compute.lazy.threads", threads)
    pa.set_cpu_count(threads)
    pd.set_option("compute.lazy.memory_budget", memory)
    pd.set_option("compute.lazy.spill_dir", spill_dir)
    share_budget(n_workers)
    # (another worker may get the same part of a file in the next query)
    pd.set_option("compute.lazy.file_cache", 0)


def _end_with_the_caller() -> None:
    """End this worker when the calling process is gone, also when it was
    killed and could not say so."""
    caller = multiprocessing.parent_process()
    assert caller is not None
    caller.join()
    os._exit(1)


def _run_task(
    directory: Path, version: int, task: str, args: tuple[object, ...], partition: int
) -> object:
    """Run a method of the ``Tasks`` of a plan."""
    global _current
    tasks = None
    if _current is not None and _current[0] == directory:
        tasks = _current[1]
    if tasks is None or tasks.version != version:
        planned = _read(directory / f"plan-{version}")
        plan, n = cast("tuple[DistributedPlan, int]", planned)
        tasks = Tasks(plan, n, _Files(directory), version, tasks)
        _current = (directory, tasks)
    return getattr(tasks, task)(*args, partition)


# -- files -------------------------------------------------------------------


class _Files:
    """Rows in the files of a directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.dropped_bytes = 0

    def put(self, name: str, value: Value) -> None:
        _write(self.directory / name, value)

    def get(self, name: str) -> Value:
        return cast("Value", _read(self.directory / name))

    def drop(self, prefix: str) -> None:
        for path in self.directory.glob(f"{prefix}*"):
            self.dropped_bytes += path.stat().st_size
            path.unlink()


class _Pickler(pickle.Pickler):
    """Leaves out frames, each of which is written to a file of its own the
    first time. ``frames`` has the names of those by their identity."""

    def __init__(
        self,
        file: io.BytesIO,
        directory: Path,
        frames: dict[int, str],
        buffer_callback: Callable[[pickle.PickleBuffer], object],
    ) -> None:
        super().__init__(file, protocol=5, buffer_callback=buffer_callback)
        self._directory = directory
        self._frames = frames

    def persistent_id(self, obj: object) -> str | None:
        if not isinstance(obj, DataFrame):
            return None
        if id(obj) not in self._frames:
            name = self._frames[id(obj)] = f"frame-{len(self._frames)}"
            _write(self._directory / name, obj)
        return self._frames[id(obj)]


class _Unpickler(pickle.Unpickler):
    def __init__(
        self, data: memoryview, directory: Path, buffers: list[memoryview]
    ) -> None:
        super().__init__(io.BytesIO(data), buffers=buffers)
        self._directory = directory

    def persistent_load(self, pid: str) -> object:
        return _read(self._directory / pid)


def _write(path: Path, value: object, frames: dict[int, str] | None = None) -> None:
    """Pickle ``value`` with the arrays in it beside the pickle, so that a
    reader can use them where they are in the file. With ``frames``, those in
    ``value`` go to files of their own."""
    buffers: list[pickle.PickleBuffer] = []
    if frames is None:
        pickled = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
    else:
        whole = io.BytesIO()
        _Pickler(whole, path.parent, frames, buffers.append).dump(value)
        pickled = whole.getvalue()
    parts = [memoryview(pickled), *(buffer.raw() for buffer in buffers)]
    sizes = pickle.dumps([part.nbytes for part in parts])
    with open(path, "wb") as file:
        file.write(len(sizes).to_bytes(8, "little"))
        file.write(sizes)
        for part in parts:
            file.write(bytes(-file.tell() % _ALIGNMENT))
            file.write(part)


def _read_rows(path: str) -> Stored:
    return cast("Stored", _read(Path(path)))


def _read(path: Path) -> object:
    with open(path, "rb") as file:
        if os.name == "nt":  # (which cannot remove a file that is mapped)
            mapped = memoryview(bytearray(file.read()))
        else:  # (changes stay in this process: a kernel may want to write)
            mapped = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY))
    at = 8 + int.from_bytes(mapped[:8], "little")
    parts = []
    for size in pickle.loads(mapped[8:at]):
        at += -at % _ALIGNMENT
        parts.append(mapped[at : at + size])
        at += size
    return _Unpickler(parts[0], path.parent, parts[1:]).load()
