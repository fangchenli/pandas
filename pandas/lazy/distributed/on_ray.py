"""
Running a distributed plan on a Ray cluster.

Every task of ``tasks.py`` is a Ray task, and what it stores are values that it
returns. Ray keeps those on the machine that made them and brings them to the
ones that read them. When a machine is lost, Ray runs the tasks again whose
values were there, which it could not do for values that workers put in its
store themselves. A partition goes to the same machine in every stage where
possible, so that rows that do not move are read where they are.

The coordinator is the calling process. It holds references and sees only
samples and summaries, and the result. Every machine has to reach the files
that the query scans by the same path.
"""

from __future__ import annotations

from collections import Counter
from contextlib import suppress
import io
import pickle
from typing import (
    TYPE_CHECKING,
    TypeAlias,
    cast,
)
import uuid

import pyarrow as pa

from pandas.compat._optional import import_optional_dependency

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
from pandas.lazy.distributed.parts import parts_for
from pandas.lazy.distributed.run import Run
from pandas.lazy.distributed.tasks import (
    StageRun,
    Tasks,
)
from pandas.lazy.threads import LazyPool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )
    from concurrent.futures import Future

    import ray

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

    Ref: TypeAlias = ray.ObjectRef
    # the query, the version of its plan, and the plan with the frames in it
    Planned: TypeAlias = tuple[str, int, Ref]


class RayWorkers:
    """The machines of the Ray cluster that this process is connected to.

    Parameters
    ----------
    threads : int, default 1
        Threads of the engine in each task, and the CPUs that Ray reserves for
        it. A machine runs as many tasks at a time as it has CPUs for.
    n_partitions : int, optional
        Into how many parts the rows of a query are divided. By default as
        many as tasks can run at a time, or a multiple of that when more than
        about 2 GB of rows would move to each. More parts need less memory at
        a time.
    memory_budget : int or str, optional
        The memory that the operators of all tasks on a machine together may
        hold, in bytes or as a size such as ``"64GB"``. By default the option
        ``compute.lazy.memory_budget``, or 60% of the memory free when a stage
        starts. Past its share a task goes on with temporary files.

    Examples
    --------
    >>> ray.init()  # doctest: +SKIP
    >>> workers = RayWorkers(threads=4)  # doctest: +SKIP
    >>> result = scan("data/*.parquet").collect(workers=workers)  # doctest: +SKIP
    """

    def __init__(
        self,
        threads: int = 1,
        n_partitions: int | None = None,
        memory_budget: float | str | None = None,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be at least 1")
        self._ray = import_optional_dependency("ray")
        self.threads = threads
        self.n_partitions = n_partitions
        self.memory_budget = budget_setting(memory_budget)
        # of the last query
        self.stage_runs: list[StageRun] = []
        self.last_plan: DistributedPlan | None = None

    def steady(self) -> RayWorkers:
        """These workers, with a number of parts that does not change.

        It is ``n_partitions``, or as many as tasks can run at a time now.
        Machines that join later are used for no more parts than that.
        """
        n = self.n_partitions or len(self._places())
        return RayWorkers(self.threads, n, self.memory_budget)

    def _places(self) -> list[str]:
        """The machines, each as often as tasks fit there."""
        places = [
            node["NodeID"]
            for node in self._ray.nodes()
            if node["Alive"]
            for _ in range(int(node["Resources"].get("CPU", 0)) // self.threads)
        ]
        if not places:
            raise ValueError(f"no machine has {self.threads} CPUs")
        return places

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
        """The result of ``plan``, in the store of Ray if it is on several
        machines. Later queries read it there."""
        # divided as the other queries are whose rows are kept
        return self._run(plan, self.steady().n_partitions, Run.kept)

    def write(self, plan: DistributedPlan, output: Output) -> list[Written]:
        """Write the result of ``plan``, each task the rows it has."""
        return self._run(plan, None, lambda run: run.written(output))

    def _run[T](
        self,
        plan: DistributedPlan,
        n_partitions: int | None,
        finish: Callable[[Run], T],
    ) -> T:
        places = self._places()
        n = self.n_partitions if n_partitions is None else n_partitions
        if n is None:
            n = parts_for(plan, len(places))
        with LazyPool(thread_name_prefix="distributed") as threads:
            run = Run(
                plan, n, _OnRay(places, self.threads, self.memory_budget, threads)
            )
            result = finish(run)
        self.stage_runs = run.stage_runs
        self.last_plan = run.plan
        return result


class _OnRay:
    """The tasks of one query on a Ray cluster."""

    def __init__(
        self,
        places: list[str],
        cpus: int,
        memory: float | str | None,
        threads: LazyPool,
    ) -> None:
        self._ray = import_optional_dependency("ray")
        self._refs = _Refs()
        self.store: Store = self._refs
        self._query = uuid.uuid4().hex
        self._places = places
        self._threads = threads
        self._task = self._ray.remote(num_cpus=cpus)(_run_task)
        self._cpus = cpus
        # (tasks that a machine runs at a time, by machine)
        self._at_a_time = Counter(places)
        self._memory = memory
        self._plans: dict[int, Ref] = {}
        # frames in the query by identity, which are stored once
        self._frames: dict[int, Ref] = {}

    def planned(self, tasks: Tasks) -> None:
        file = io.BytesIO()
        pickler = _Pickler(file, self._frame)
        pickler.dump((tasks.plan, tasks.n))
        self._plans[tasks.version] = self._ray.put((file.getvalue(), pickler.frames))

    def _frame(self, frame: DataFrame) -> Ref:
        if id(frame) not in self._frames:
            self._frames[id(frame)] = self._ray.put(frame)
        return self._frames[id(frame)]

    def on_all(
        self,
        tasks: Tasks,
        task: str,
        args: tuple[object, ...],
        partitions: Sequence[int],
    ) -> list[object]:
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        plan = self._plans[tasks.version]
        results = []
        stored: list[list[Ref]] = []
        for i in partitions:
            reads = tasks.reads(task, args, i)
            writes = tasks.writes(task, args, i)
            place = self._places[i % len(self._places)]
            returned = self._task.options(
                name=f"{task} {args[0]}",
                num_returns=1 + len(writes),
                # elsewhere when that machine is gone
                scheduling_strategy=NodeAffinitySchedulingStrategy(place, soft=True),
            ).remote(
                (self._query, tasks.version, [plan]),
                (self._cpus, self._at_a_time[place], self._memory),
                (task, args, i),
                reads,
                writes,
                *map(self._refs.ref, reads),
            )
            result, *values = returned if writes else [returned]
            results.append(result)
            stored.append(values)
            self._refs.add(dict(zip(writes, values, strict=True)))
        try:
            return self._ray.get(results)
        except self._ray.exceptions.RayTaskError as error:
            for result in results:
                self._ray.cancel(result)
            # Ray prints the errors that nobody asked for, and those of a
            # failed task are in all that it returns
            for result, values in zip(results, stored, strict=True):
                try:
                    self._ray.get(result)
                except self._ray.exceptions.RayError:
                    for value in values:
                        with suppress(self._ray.exceptions.RayError):
                            self._ray.get(value)
            # as if it was raised here
            raise error.cause from error

    def beside(self, work: Callable[[], int]) -> Future[int]:
        return self._threads.submit(work)

    def bring(self, kept: Kept) -> None:
        self._refs.add(cast("dict[str, Ref]", kept.held))

    def keep(
        self, names: list[str], placement: Placement, schema: Schema, n: int
    ) -> Kept:
        new = kept_names(len(names))
        refs = _Refs()
        refs.add({k: self._refs.ref(old) for k, old in zip(new, names, strict=True)})

        def get(name: str) -> Stored:
            return cast("Stored", refs.get(name))

        return Kept(
            new,
            placement,
            schema,
            n,
            held={name: refs.ref(name) for name in new},
            get=get,
            runtime=type(self),
        )


class _Refs:
    """Rows in the store of Ray, by name."""

    def __init__(self) -> None:
        self._ray = import_optional_dependency("ray")
        self._refs: dict[str, Ref] = {}

    def ref(self, name: str) -> Ref:
        return self._refs[name]

    def add(self, refs: dict[str, Ref]) -> None:
        self._refs.update(refs)

    def put(self, name: str, value: Value) -> None:
        self._refs[name] = self._ray.put(value)

    def get(self, name: str) -> Value:
        ref = self._refs[name]
        # ``get`` alone sometimes took a second longer for a value on another
        # machine, as if it had missed that the value arrived
        self._ray.wait([ref], fetch_local=True)
        return self._ray.get(ref)

    def drop(self, prefix: str) -> None:
        # (those that a lost machine had are made again all the same, as long as
        # something later needs them)
        for name in [name for name in list(self._refs) if name.startswith(prefix)]:
            del self._refs[name]


class _Pickler(pickle.Pickler):
    """Leaves out frames, and has references to them in ``frames``."""

    def __init__(self, file: io.BytesIO, ref: Callable[[DataFrame], Ref]) -> None:
        super().__init__(file, protocol=5)
        self._ref = ref
        self.frames: list[Ref] = []

    def persistent_id(self, obj: object) -> int | None:
        if not isinstance(obj, DataFrame):
            return None
        self.frames.append(self._ref(obj))
        return len(self.frames) - 1


class _Unpickler(pickle.Unpickler):
    def __init__(self, data: bytes, frames: Sequence[DataFrame]) -> None:
        super().__init__(io.BytesIO(data))
        self._frames = frames

    def persistent_load(self, pid: int) -> DataFrame:
        return self._frames[pid]


# -- in a worker -------------------------------------------------------------

# the query this worker last ran a task of
_current: tuple[str, Tasks] | None = None


class _Values:
    """What a task was given, and what it has to return."""

    def __init__(self, given: dict[str, Value]) -> None:
        self._given = given
        self.put_there: dict[str, Value] = {}

    def put(self, name: str, value: Value) -> None:
        self.put_there[name] = value

    def get(self, name: str) -> Value:
        return self._given[name]

    def drop(self, prefix: str) -> None:
        raise NotImplementedError


def _run_task(
    planned: tuple[str, int, list[Ref]],
    share: tuple[int, int, float | str | None],
    work: tuple[str, tuple[object, ...], int],
    reads: list[str],
    writes: list[str],
    *values: Value,
) -> object:
    """Run a method of the ``Tasks`` of a plan. Returns its result and then
    what it stored, in the order of ``writes``."""
    global _current
    import ray

    threads, at_a_time, memory = share
    pd.set_option("compute.lazy.memory_budget", memory)
    share_budget(at_a_time)
    # (another process may get the same part of a file in the next query)
    pd.set_option("compute.lazy.file_cache", 0)
    if pd.get_option("compute.lazy.threads") != threads:
        pd.set_option("compute.lazy.threads", threads)
        pa.set_cpu_count(threads)
    query, version, (plan_ref,) = planned
    store = _Values(dict(zip(reads, values, strict=True)))
    tasks = None
    if _current is not None and _current[0] == query:
        tasks = _current[1]
    if tasks is None or tasks.version != version:
        data, frames = ray.get(plan_ref)
        unpickled = _Unpickler(data, ray.get(frames)).load()
        plan, n = cast("tuple[DistributedPlan, int]", unpickled)
        tasks = Tasks(plan, n, store, version, tasks)
        _current = (query, tasks)
    tasks.store = store
    task, args, partition = work
    result = getattr(tasks, task)(*args, partition)
    # (rows that this process can see stay in the memory of the machine)
    tasks.store = _Values({})
    if not writes:
        return result
    return (result, *(store.put_there[name] for name in writes))
