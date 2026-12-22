"""
A query planned for several workers: steps, the exchanges between them and
the stages they form.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Literal,
    TypeAlias,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )

    from pandas.lazy.distributed.planner import Planner
    from pandas.lazy.plan import LogicalPlan

    # what ``json.dumps`` takes
    PlainValue: TypeAlias = (
        str | int | Sequence["PlainValue"] | Mapping[str, "PlainValue"] | None
    )

ExchangeKind: TypeAlias = Literal["hash", "range", "broadcast", "gather", "summary"]
Role: TypeAlias = Literal["whole", "partial", "merge"]

# the ``keys`` of a range exchange that puts rows back in row order
ROW_POSITION = "<row position>"


@dataclass(frozen=True)
class Placement:
    """Where the rows of a step's output are.

    Parameters
    ----------
    split : bool
        False when they are all on one worker.
    keys : tuple of frozenset of str
        Columns whose hash decides a row's worker, in the order they were
        hashed; empty when no hash does. The columns of one entry hold equal
        values in every row (both keys of an inner join), so any of them
        names it. Every hash exchange of a query makes the same number of
        partitions and hashes values that compare equal to the same number
        whatever their dtype, so two inputs placed by matching keys are
        placed alike.
    in_order : bool
        True when each partition is a run of consecutive rows.
    """

    split: bool
    keys: tuple[frozenset[str], ...] = ()
    in_order: bool = True


ONE_WORKER = Placement(split=False)


@dataclass(frozen=True, eq=False)
class Step:
    """A logical node as run by the single-node engine on one partition.

    ``role`` is "whole" for the node itself, "partial" for its first half on
    each partition and "merge" for the half that combines those.
    ``ordered`` is True when something downstream sees the order of its rows.
    ``fallback`` says why a node that could not be split runs on one worker.
    """

    node: LogicalPlan
    inputs: tuple[Step | Exchange, ...]
    placement: Placement
    role: Role = "whole"
    rows: int | None = None
    ordered: bool = True
    fallback: str | None = None

    def describe(self) -> str:
        text = repr(self.node)
        if self.role != "whole":
            text += f" [{self.role}]"
        if self.fallback is not None:
            text += f" [on one worker: {self.fallback}]"
        return text


@dataclass(frozen=True, eq=False)
class Exchange:
    """Rows moving between workers.

    - "hash": each row to the worker its ``keys`` hash to
    - "range": each row to the worker that holds its range of ``keys``
    - "broadcast": every row to every worker
    - "gather": every row to one worker
    - "summary": the rows stay; a few values per partition go to the
      coordinator and back (a carry, or a whole-column aggregate)

    ``with_positions`` is True when something downstream sees the row order,
    so rows have to carry their positions.
    """

    input: Step
    kind: ExchangeKind
    keys: tuple[str, ...] = ()
    with_positions: bool = False
    why: str = ""
    # for "range", whether each key's largest values go to the first worker
    descending: tuple[bool, ...] = ()

    @property
    def placement(self) -> Placement:
        if self.kind == "hash":
            return Placement(
                True, tuple(frozenset({key}) for key in self.keys), in_order=False
            )
        if self.kind == "range":
            return Placement(True)
        if self.kind == "summary":
            return self.input.placement
        return ONE_WORKER

    def describe(self) -> str:
        text: str = self.kind
        if self.keys:
            down = self.descending or (False,) * len(self.keys)
            keys = (k + " desc" * d for k, d in zip(self.keys, down, strict=True))
            text += f" by [{', '.join(keys)}]"
        if self.why:
            text += f" ({self.why})"
        if self.input.rows is not None and self.kind != "summary":
            text += f", ~{self.input.rows:,} rows"
        if self.with_positions:
            text += ", with row positions"
        return text


@dataclass(eq=False)
class Stage:
    """Steps that run on a worker without waiting for another one."""

    number: int
    root: Step
    # stages this one reads, in the order their inputs appear
    reads: list[Stage] = field(default_factory=list)
    n_steps: int = 0

    @property
    def split(self) -> bool:
        return self.root.placement.split


@dataclass(eq=False)
class DistributedPlan:
    """The stages of a query, each after the ones it reads."""

    root: Step
    # moves the last step's rows to the caller; None when one worker has them
    result: Exchange | None
    # the stages started by an earlier plan of the same query, which stay as
    # they are: the last step of each to its number
    started: dict[Step, int] = field(default_factory=dict)
    # other steps that end a stage although their rows do not move
    apart: frozenset[Step] = frozenset()
    # makes this plan again when the sizes of finished stages are known
    planner: Planner | None = None
    # ``strict`` of ``collect``, for each stage
    strict: bool = False
    stages: list[Stage] = field(init=False)
    exchanges: list[Exchange] = field(init=False)
    _next: int = field(init=False)
    steps: list[Step] = field(init=False)

    def __post_init__(self) -> None:
        self.stages = []
        self._next = max(self.started.values(), default=0) + 1
        self.exchanges = []
        self.steps = []
        uses: Counter[int] = Counter()
        self._collect(self.root, uses, set())
        self._shared = {
            id(step) for step in self.steps if uses[id(step)] > 1 and step.inputs
        }
        self._shared |= {id(step) for step in (*self.started, *self.apart)}
        self._stage_of: dict[int, Stage] = {}
        self._cut(self.root)
        if self.result is not None:
            self.exchanges.append(self.result)

    def __getstate__(self) -> dict[str, object]:
        # for a worker, which looks steps up by their identity there
        state = self.__dict__ | {"planner": None}
        for name in ("_shared", "_stage_of"):
            del state[name]
        return state

    def _collect(self, step: Step, uses: Counter[int], done: set[int]) -> None:
        if id(step) in done:
            return
        done.add(id(step))
        for item in step.inputs:
            source = item.input if isinstance(item, Exchange) else item
            uses[id(source)] += 1
            self._collect(source, uses, done)
            if isinstance(item, Exchange):
                self.exchanges.append(item)
        self.steps.append(step)

    def _cut(self, root: Step) -> Stage:
        """The stage that ends in ``root``, after the stages it reads."""
        if id(root) in self._stage_of:
            return self._stage_of[id(root)]
        stage = Stage(0, root)
        self._stage_of[id(root)] = stage

        def walk(step: Step) -> None:
            stage.n_steps += 1
            for item in step.inputs:
                source = self._stage_input(item)
                if source is None:
                    assert isinstance(item, Step)
                    walk(item)
                elif (read := self._cut(source)) not in stage.reads:
                    stage.reads.append(read)

        walk(root)
        self.stages.append(stage)
        number = self.started.get(root)
        if number is None:
            number = self._next
            self._next += 1
        stage.number = number
        return stage

    def _stage_input(self, item: Step | Exchange) -> Step | None:
        """The last step of the stage ``item`` reads; None when ``item``
        belongs to the stage of its consumer."""
        if isinstance(item, Exchange):
            return item.input
        return item if id(item) in self._shared else None

    @property
    def fallbacks(self) -> list[Step]:
        """The steps that could not be split."""
        return [step for step in self.steps if step.fallback is not None]

    def count(self, kind: ExchangeKind) -> int:
        """How many exchanges of a kind the query makes."""
        return sum(exchange.kind == kind for exchange in self.exchanges)

    def to_text(self) -> str:
        """The stages, one block each, in an order they can run in."""
        kinds = Counter(exchange.kind for exchange in self.exchanges)
        moves = ", ".join(f"{n} {kind}" for kind, n in kinds.items()) or "none"
        lines = [
            f"DISTRIBUTED QUERY PLAN ({len(self.stages)} stages)",
            f"Exchanges: {moves}",
            f"Steps that could not be split: {len(self.fallbacks)}",
        ]
        for stage in self.stages:
            where = "every worker" if stage.split else "one worker"
            lines += ["", f"Stage {stage.number} ({where})"]
            self._add_step(lines, stage.root, 1)
        if self.result is not None:
            lines += ["", f"Result: {self.result.describe()}"]
        return "\n".join(lines)

    def _add_step(self, lines: list[str], step: Step, depth: int) -> None:
        lines.append("  " * depth + step.describe())
        for item in step.inputs:
            source = self._stage_input(item)
            if source is None:
                assert isinstance(item, Step)
                self._add_step(lines, item, depth + 1)
                continue
            number = self._stage_of[id(source)].number
            how = item.describe() if isinstance(item, Exchange) else "in place"
            lines.append("  " * (depth + 1) + f"<- stage {number}: {how}")

    def to_dict(self) -> dict[str, PlainValue]:
        """The same, as plain values."""

        def step_dict(step: Step) -> dict[str, PlainValue]:
            return {
                "type": type(step.node).__name__,
                "node": repr(step.node),
                "role": step.role,
                "fallback": step.fallback,
                "estimated_rows": step.rows,
                "inputs": [input_dict(item) for item in step.inputs],
            }

        def input_dict(item: Step | Exchange) -> dict[str, PlainValue]:
            source = self._stage_input(item)
            if source is None:
                assert isinstance(item, Step)
                return step_dict(item)
            read: dict[str, PlainValue] = {"stage": self._stage_of[id(source)].number}
            if isinstance(item, Exchange):
                read["exchange"] = exchange_dict(item)
            return read

        def exchange_dict(exchange: Exchange) -> dict[str, PlainValue]:
            return {
                "kind": exchange.kind,
                "keys": list(exchange.keys),
                "descending": list(exchange.descending),
                "with_positions": exchange.with_positions,
                "why": exchange.why,
                "estimated_rows": exchange.input.rows,
            }

        return {
            "stages": [
                {
                    "number": stage.number,
                    "split": stage.split,
                    "reads": [read.number for read in stage.reads],
                    "plan": step_dict(stage.root),
                }
                for stage in self.stages
            ],
            "result": None if self.result is None else exchange_dict(self.result),
        }
