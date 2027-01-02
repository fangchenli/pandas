"""
Type system for lazy pandas.

Provides LazyDtype for type tracking and Schema for column metadata.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
    replace,
)
from datetime import timezone
import functools
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)
from zoneinfo import ZoneInfo

import numpy as np

from pandas.lazy.naming import extract_output_name

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )
    import weakref

    import pyarrow as pa

    from pandas._typing import DtypeObj

    from pandas import (
        CategoricalDtype,
        DataFrame,
        DatetimeTZDtype,
        Index,
    )
    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import Call

NASemantics = Literal["nan", "na", "arrow"]
ObjectKind = Literal["decimal", "date"]


@dataclass(frozen=True, slots=True)
class LazyDtype:
    """
    Lazy type representation with nullability tracking.

    The planned type of a column: its pandas dtype, its storage (NumPy or
    Arrow, which decides the kernels) and whether it may hold nulls.

    ``na_semantics`` is how eager pandas treats a missing value of this
    column, which the storage alone does not tell (``str``,
    ``string[pyarrow]`` and ``ArrowDtype(large_string)`` all store Arrow
    ``large_string``):

    - ``"nan"``: NumPy dtypes, ``str`` and ``Categorical``. A comparison or
      predicate is a NumPy bool, a missing value comparing False (``!=``:
      True).
    - ``"na"``: masked ``Int*``/``Float*``/``boolean`` and ``string``
      (``pd.NA``). Kleene logic; results are masked.
    - ``"arrow"``: ``ArrowDtype``. Kleene logic; results are ``ArrowDtype``.

    Left as None, it is derived from the other fields: a nullable NumPy
    int/bool is masked, a ``large_string`` string or a dictionary is ``str``
    / ``Categorical``, any other Arrow type is ``ArrowDtype``.
    """

    category: str  # "numeric", "string", "datetime", "boolean", "object"
    numpy_dtype: np.dtype | None  # Specific dtype if known
    arrow_type: pa.DataType | None  # Arrow type if known
    nullable: bool  # Whether nulls are possible
    na_semantics: NASemantics | None = None
    # The column's pandas extension dtype when the engine has no storage of
    # its own for it (periods, intervals, times with a zone): the values travel as
    # Python objects, times as Arrow timestamps (``arrow_zone_type``), and the
    # result gets this dtype back.
    pandas_dtype: Any = None
    # The CategoricalDtype of a categorical column (stored as an Arrow
    # dictionary, see ``from_pandas_dtype``), for as long as an operation
    # hands the column on as it is. None once the categories are unknown.
    categorical: CategoricalDtype | None = None
    # A NumPy bool column that a step gave missing values (a left join, a
    # shift): masked here, a column of Python objects in eager pandas (True,
    # False and NaN), in which a missing value compares False (``!=``: True).
    # The engine does not read this; capture does, which promises eager's values.
    object_in_eager: bool = field(default=False, compare=False)
    # What the values of a column of Python objects are, where the plan knows it:
    # ``decimal.Decimal`` or ``datetime.date``, as for the DECIMAL and DATE columns of
    # a file. As in eager pandas, a sum over no values is the whole number 0.
    objects: ObjectKind | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.na_semantics is None:
            object.__setattr__(self, "na_semantics", self._default_na_semantics())

    def _default_na_semantics(self) -> NASemantics:
        import pyarrow as pa

        t = self.arrow_type
        if t is not None:
            if pa.types.is_dictionary(t) and self.category != "object":
                return "nan"
            if self.category == "string" and pa.types.is_large_string(t):
                return "nan"
            return "arrow"
        np_dt = self.numpy_dtype
        if self.nullable and np_dt is not None and np.dtype(np_dt).kind in "iub":
            return "na"
        return "nan"

    @classmethod
    def from_pandas_dtype(cls, dtype: DtypeObj, has_nulls: bool = False) -> LazyDtype:
        """
        Create LazyDtype from pandas/numpy dtype.

        Parameters
        ----------
        dtype : dtype
            A pandas or numpy dtype.
        has_nulls : bool, default False
            Whether the data contains null values.

        Returns
        -------
        LazyDtype

        Notes
        -----
        String type handling:
        - ``pd.StringDtype()`` -> category="string"
        - ``pd.ArrowDtype(pa.string())`` -> category="string" (via from_arrow_type)
        - ``np.dtype("object")`` -> category="object" (not string, since object
          can hold mixed types)

        For object dtype columns that are known to contain only strings,
        consider converting to StringDtype first.
        """
        import pandas as pd

        # Handle ArrowDtype first
        if isinstance(dtype, pd.ArrowDtype):
            return cls.from_arrow_type(dtype.pyarrow_dtype)

        # Handle pandas StringDtype (includes string[python], string[pyarrow])
        if isinstance(dtype, pd.StringDtype):
            # ``str`` (na_value=NaN) or ``string`` (pd.NA)
            na: NASemantics = "na" if dtype.na_value is pd.NA else "nan"
            if dtype.storage == "pyarrow":
                import pyarrow as pa

                # Arrow-backed string uses large_string internally
                return cls("string", None, pa.large_string(), has_nulls, na)
            return cls("string", None, None, has_nulls, na)

        # Categorical -> Arrow dictionary. extract_array wraps Categorical
        # zero-copy as a pa.DictionaryArray, and acero hash-aggregates
        # dictionary keys ~5x faster than raw strings; the schema must
        # report arrow storage so that the group-by gets it (10M rows by a
        # category: ~20 ms, against 313 as Python objects).
        if isinstance(dtype, pd.CategoricalDtype):
            import pyarrow as pa

            cat_dtype = dtype.categories.dtype
            ordered = bool(dtype.ordered)
            if not _categories_in_arrow(dtype):
                # categories Arrow has no type for (the intervals of
                # ``pd.cut``, periods, text mixed with numbers): kept as a
                # pandas Categorical, see ``categories_outside_arrow``
                return cls(
                    "object",
                    np.dtype("object"),
                    None,
                    True,
                    pandas_dtype=dtype,
                    categorical=dtype,
                )
            if cat_dtype == np.dtype("object") or str(cat_dtype) in ("str", "string"):
                return cls(
                    "string",
                    None,
                    pa.dictionary(pa.int32(), pa.large_string(), ordered=ordered),
                    True,
                    categorical=dtype,
                )
            return cls(
                "numeric",
                np.dtype(cat_dtype),  # type: ignore[arg-type]
                pa.dictionary(
                    pa.int32(), pa.from_numpy_dtype(cat_dtype), ordered=ordered
                ),
                True,
                categorical=dtype,
            )

        # Handle nullable extension dtypes (Int64, Float64, boolean, etc.)
        # These must be checked before the standard is_*_dtype checks because
        # is_integer_dtype(Int64Dtype()) returns True but np.dtype() fails on it
        if isinstance(dtype, pd.api.extensions.ExtensionDtype):
            # Get the underlying numpy dtype if available
            numpy_dtype = getattr(dtype, "numpy_dtype", None)
            if numpy_dtype is not None:
                numpy_dtype = np.dtype(numpy_dtype)

            if pd.api.types.is_integer_dtype(dtype):
                return cls("numeric", numpy_dtype, None, True)  # nullable ints
            elif pd.api.types.is_float_dtype(dtype):
                return cls("numeric", numpy_dtype, None, True, "na")
            elif pd.api.types.is_bool_dtype(dtype):
                return cls("boolean", numpy_dtype, None, True)
            else:
                # (as for times without a zone, missing ones are found later)
                nulls = has_nulls or not isinstance(dtype, pd.DatetimeTZDtype)
                return cls("object", np.dtype("object"), None, nulls, None, dtype)

        # Handle numpy/pandas numeric types
        if pd.api.types.is_integer_dtype(dtype):
            return cls("numeric", np.dtype(dtype), None, has_nulls)
        elif pd.api.types.is_float_dtype(dtype):
            return cls("numeric", np.dtype(dtype), None, True)  # floats can have NaN
        elif pd.api.types.is_bool_dtype(dtype):
            return cls("boolean", np.dtype(dtype), None, has_nulls)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            return cls("datetime", np.dtype(dtype), None, has_nulls)
        elif isinstance(dtype, np.dtype) and dtype.kind == "m":
            # timedelta keeps the "object" category but its NumPy dtype, so
            # temporal arithmetic can be typed
            return cls("object", dtype, None, has_nulls)
        else:
            # This includes np.dtype("object") - we explicitly categorize as "object"
            # not "string", since object dtype can hold mixed Python types
            return cls("object", np.dtype("object"), None, has_nulls)

    @classmethod
    def from_arrow_type(cls, arrow_type: pa.DataType) -> LazyDtype:
        """Create LazyDtype from Arrow type."""
        import pyarrow as pa

        if pa.types.is_integer(arrow_type):
            return cls(
                "numeric",
                np.dtype(arrow_type.to_pandas_dtype()),
                arrow_type,
                True,
                "arrow",
            )
        elif pa.types.is_floating(arrow_type):
            return cls(
                "numeric",
                np.dtype(arrow_type.to_pandas_dtype()),
                arrow_type,
                True,
                "arrow",
            )
        elif pa.types.is_boolean(arrow_type):
            return cls("boolean", np.dtype("bool"), arrow_type, True, "arrow")
        elif pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
            return cls("string", None, arrow_type, True, "arrow")
        elif pa.types.is_timestamp(arrow_type):
            return cls("datetime", None, arrow_type, True, "arrow")
        else:
            return cls("object", np.dtype("object"), arrow_type, True, "arrow")

    @property
    def categories_outside_arrow(self) -> bool:
        """A categorical whose categories have no Arrow type (intervals,
        periods, text mixed with numbers). The physical engine stores
        categoricals as Arrow dictionaries, so a plan that reads one runs
        in the reference evaluator."""
        return self.categorical is not None and self.arrow_type is None

    def to_pandas_dtype(self) -> DtypeObj:
        """The eager pandas dtype this stands for, as far as the model can tell.

        The inverse of :meth:`from_pandas_dtype` where that is one-to-one. A
        dictionary type is a categorical: its ``CategoricalDtype`` while the
        categories are known (``categorical``), object once they are not.
        """
        import pyarrow as pa

        import pandas as pd

        na = self.na_semantics
        if self.pandas_dtype is not None:
            return self.pandas_dtype
        if self.arrow_type is not None and na == "arrow":
            return pd.ArrowDtype(self.arrow_type)
        if self.arrow_type is not None and pa.types.is_dictionary(self.arrow_type):
            if self.categorical is not None:
                return self.categorical
            return np.dtype("object")
        if self.is_string():
            storage = "pyarrow" if self.arrow_type is not None else "python"
            return pd.StringDtype(storage, na_value=pd.NA if na == "na" else np.nan)
        if self.arrow_type is not None:
            return pd.ArrowDtype(self.arrow_type)
        if self.numpy_dtype is None:
            return np.dtype("object")
        np_dtype = np.dtype(self.numpy_dtype)
        if na == "na" and np_dtype.kind in "iuf":
            prefix = {"i": "Int", "u": "UInt", "f": "Float"}[np_dtype.kind]
            return pd.api.types.pandas_dtype(f"{prefix}{np_dtype.itemsize * 8}")
        if na == "na" and np_dtype.kind == "b":
            return pd.BooleanDtype()
        return np_dtype

    def is_numeric(self) -> bool:
        return self.category == "numeric"

    def is_string(self) -> bool:
        return self.category == "string"

    def is_datetime(self) -> bool:
        return self.category == "datetime"

    def is_boolean(self) -> bool:
        return self.category == "boolean"

    def as_nullable(self) -> LazyDtype:
        """Return an equivalent dtype whose ``nullable`` flag is set.

        Used by schema resolution wherever an operation can introduce missing
        values that the input dtype does not itself advertise (the null-adding
        side of an outer join, a positional shift, a mixed-type concat). Keeping
        ``nullable`` truthful there is what stops the optimizer's
        ``col - col -> 0`` style rewrites from firing on NaN-capable columns.
        """
        return self.with_nullable(True)

    def with_nullable(self, nullable: bool) -> LazyDtype:
        """This dtype with the ``nullable`` flag set to ``nullable``.

        An explicit ``na_semantics`` is kept; a derived one is derived again
        (a nullable NumPy int/bool stands for a masked one).
        """
        if nullable == self.nullable:
            return self
        if self.na_semantics == self._default_na_semantics():
            return replace(self, nullable=nullable, na_semantics=None)
        return replace(self, nullable=nullable)

    def after_introducing_nulls(self) -> LazyDtype:
        """Model the eager dtype once an operation fills some rows with NaN/NA.

        Used for the null-adding side of an outer join and for positional
        shifts/diffs. NumPy int/unsigned arrays cannot hold NaN, so pandas
        widens them to ``float64``; a NumPy bool becomes a masked ``boolean``
        (eager: object); masked, float, and Arrow dtypes already carry nulls
        in place and only gain the nullable flag. Keeping this faithful both
        blocks the ``col - col -> 0`` rewrite and lets the output dtype
        contract match eager.
        """
        subtype = getattr(self.pandas_dtype, "subtype", None)
        if subtype is not None and np.dtype(subtype).kind in "iu":
            # an interval of integers: its missing rows make it one of floats
            from pandas import IntervalDtype

            widened = IntervalDtype("float64", self.pandas_dtype.closed)
            return replace(self, pandas_dtype=widened, nullable=True)
        if self.nullable:
            return self
        if self.arrow_type is not None:
            return self.as_nullable()
        if self.numpy_dtype is not None:
            kind = np.dtype(self.numpy_dtype).kind
            if kind in ("i", "u"):
                return LazyDtype("numeric", np.dtype("float64"), None, True)
            if kind == "b":
                # eager makes it an object column of True / False / NaN;
                # a masked boolean holds the same without boxing a value
                objects = self.na_semantics == "nan" or self.object_in_eager
                return LazyDtype(
                    "boolean",
                    np.dtype("bool"),
                    None,
                    True,
                    "na",
                    object_in_eager=objects,
                )
        return self.as_nullable()

    @property
    def storage_backend(self) -> str:
        """
        Return the physical storage backend: 'numpy' or 'arrow'.

        Used by the optimizer for engine selection decisions.
        """
        if self.arrow_type is not None:
            return "arrow"
        return "numpy"

    def __repr__(self) -> str:
        parts = [f"category={self.category!r}"]
        if self.numpy_dtype is not None:
            parts.append(f"numpy={self.numpy_dtype}")
        if self.arrow_type is not None:
            parts.append(f"arrow={self.arrow_type}")
        if self.nullable:
            parts.append("nullable")
        if self.na_semantics != self._default_na_semantics():
            parts.append(f"na={self.na_semantics}")
        if self.object_in_eager:
            parts.append("objects in eager")
        if self.objects is not None:
            parts.append(f"objects={self.objects}")
        return f"LazyDtype({', '.join(parts)})"


def _not_compared(dtypes: Iterable[LazyDtype]) -> list[tuple[bool, str | None]]:
    """What ``==`` of two types leaves out."""
    return [(d.object_in_eager, d.objects) for d in dtypes]


# LazyDtype by dtype object and nulls, across frames: a query reads its
# frames' schemas several times, and a frame repeats a few dtypes
# (ClickBench's 105 columns: 8). Keyed by the dtype's id, with the dtype kept
# alive in the entry (hashing an extension dtype is slow).
_LAZY_DTYPES: dict[tuple[int, bool], tuple[object, LazyDtype]] = {}
# the column names of a frame's columns Index, as text
_COLUMN_NAMES: dict[int, tuple[object, list[str]]] = {}
_CACHE_MAX = 1024
_DERIVED_MAX = 64


def _lazy_dtype_of(dtype: DtypeObj, nulls: bool) -> LazyDtype:
    """``LazyDtype.from_pandas_dtype(dtype, nulls)``, remembered."""
    key = (id(dtype), nulls)
    found = _LAZY_DTYPES.get(key)
    if found is not None and found[0] is dtype:
        return found[1]
    lazy = LazyDtype.from_pandas_dtype(dtype, nulls)
    if getattr(dtype, "categories", None) is not None:
        # (not kept: its categories can be large)
        return lazy
    if len(_LAZY_DTYPES) >= _CACHE_MAX:
        _LAZY_DTYPES.clear()
    _LAZY_DTYPES[key] = (dtype, lazy)
    return lazy


@functools.lru_cache(maxsize=64)
def arrow_zone_type(dtype: DatetimeTZDtype) -> pa.DataType | None:
    """The Arrow type of the times of ``dtype``, or None if Arrow has no name for the
    zone (an offset with seconds, the local zone or a file of ``dateutil``)."""
    import pyarrow as pa

    tz = dtype.tz
    if not (isinstance(tz, (timezone, ZoneInfo)) or type(tz).__module__ == "pytz"):
        return None
    try:
        return pa.timestamp(dtype.unit, pa.lib.tzinfo_to_string(tz))
    except (ValueError, TypeError):
        return None


def arrow_type_of_times(dtype: LazyDtype | None) -> pa.DataType | None:
    """The Arrow type in which the engine holds the times of ``dtype``; None for times
    in NumPy (with a zone: if Arrow has no name for it) and for other types."""
    import pyarrow as pa

    from pandas import DatetimeTZDtype

    if dtype is None:
        return None
    if isinstance(dtype.pandas_dtype, DatetimeTZDtype):
        return arrow_zone_type(dtype.pandas_dtype)
    kind = dtype.arrow_type
    return kind if kind is not None and pa.types.is_timestamp(kind) else None


def column_names(columns: Index) -> list[str]:
    """The labels of ``columns`` as text, remembered for the Index object
    (an Index is immutable; text labels of Arrow storage cost a
    conversion each time)."""
    found = _COLUMN_NAMES.get(id(columns))
    if found is not None and found[0] is columns:
        return found[1]
    names = [str(name) for name in columns.tolist()]
    if len(_COLUMN_NAMES) >= _CACHE_MAX:
        _COLUMN_NAMES.clear()
    _COLUMN_NAMES[id(columns)] = (columns, names)
    return names


def _categories_in_arrow(dtype: CategoricalDtype) -> bool:
    """Whether Arrow can hold the categories of ``dtype`` as a dictionary:
    text, or NumPy values of one kind."""
    import pyarrow as pa

    from pandas.api.types import infer_dtype

    cat_dtype = dtype.categories.dtype
    if str(cat_dtype) in ("str", "string"):
        return True
    if cat_dtype == np.dtype("object"):
        return infer_dtype(dtype.categories, skipna=True) in ("string", "empty")
    if not isinstance(cat_dtype, np.dtype):
        return False
    try:
        pa.from_numpy_dtype(cat_dtype)
    except (TypeError, ValueError, NotImplementedError):
        return False
    return True


def _cheap_has_nulls(ser: Any) -> bool:
    """
    Null presence from metadata only — never scans column data.

    - Arrow-backed arrays: null_count is chunk metadata (O(num_chunks))
    - Masked extension arrays (Int64, Float64, boolean): mask.any() is a
      fast vectorized check on a bool array
    - NumPy int/uint/bool: cannot hold nulls
    - NumPy float/object/datetime: would require an O(n) scan; report
      False and let kernels handle actual NaN values at execution time
    """
    arr = getattr(ser, "array", ser)
    pa_arr = getattr(arr, "_pa_array", None)
    if pa_arr is not None:
        return pa_arr.null_count > 0
    mask = getattr(arr, "_mask", None)
    if mask is not None:
        return bool(mask.any())
    return False


def _index_fields_from_index(index: Index) -> dict[str, LazyDtype]:
    """Model a DataFrame's index as the columns ``reset_index()`` would add.

    Each level maps to the name reset_index would give it: the level's name,
    or ``"index"`` for a single unnamed index / ``"level_N"`` for unnamed
    MultiIndex levels — matching pandas.
    """
    import pandas as pd

    fields: dict[str, LazyDtype] = {}
    if isinstance(index, pd.MultiIndex):
        for level, name in enumerate(index.names):
            col = name if name is not None else f"level_{level}"
            fields[str(col)] = LazyDtype.from_pandas_dtype(
                index._get_level_values(level).dtype, False
            )
    else:
        name = index.name if index.name is not None else "index"
        fields[str(name)] = LazyDtype.from_pandas_dtype(index.dtype, False)
    return fields


@dataclass
class Schema:
    """Schema for lazy operations - column names and types.

    ``fields`` are the visible columns. ``index_fields`` models the row index
    (name -> dtype, in order) that a later ``reset_index()`` would materialize
    as leading columns; it is metadata and does not appear in ``names``/``len``
    until reset_index moves it into ``fields``.
    """

    fields: dict[str, LazyDtype]
    index_fields: dict[str, LazyDtype] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._derived: dict[tuple[int, ...], tuple[tuple[object, ...], Schema]] = {}
        # by the id of a call over these columns and whether it is one of a group-by:
        # the call and its type (see type_inference)
        self.call_dtypes: dict[
            tuple[int, bool], tuple[weakref.ref[Call], LazyDtype]
        ] = {}

    def __reduce__(self) -> tuple[type[Schema], tuple[object, ...]]:
        # (what is remembered goes by the ids of objects)
        return Schema, (self.fields, self.index_fields)

    def derive(self, parts: tuple[object, ...], make: Callable[[], Schema]) -> Schema:
        """The schema of a plan node over this one. ``parts``: all else that it
        depends on. The optimizer builds most nodes again over an input of the same
        schema, with the same expressions: they get the same schema."""
        key = tuple(map(id, parts))
        known = self._derived.get(key)
        if known is None:
            if len(self._derived) >= _DERIVED_MAX:
                self._derived.clear()
            made = make()
            # (other expressions often give the same columns: what is known about
            # the first schema of these is then known for all)
            for _, other in self._derived.values():
                if made.same_as(other):
                    made = other
                    break
            # (with the parts, so that no other object gets their ids)
            known = self._derived[key] = parts, made
        return known[1]

    def same_as(self, other: Schema) -> bool:
        """Whether ``other`` has the same columns in the same order."""
        return (
            len(self.fields) == len(other.fields)
            and self.fields == other.fields
            and [*self.fields] == [*other.fields]
            and self.index_fields == other.index_fields
            and [*self.index_fields] == [*other.index_fields]
            # (which the comparison of the types leaves out)
            and _not_compared(self.fields.values())
            == _not_compared(other.fields.values())
        )

    @property
    def names(self) -> list[str]:
        """Return column names."""
        return list(self.fields.keys())

    @classmethod
    def from_dataframe(cls, df: DataFrame) -> Schema:
        """Build schema from DataFrame.

        This must be O(1) per column: to scan 3 columns of 10M rows with
        isna().any() for the nullability flag takes ~5 ms. The flag only
        feeds advisory dtype inference, so it is derived from metadata
        that is free to read: Arrow null counts (chunk
        metadata), extension-array masks, and the fact that NumPy
        int/uint/bool arrays cannot hold nulls. NumPy float/object
        columns report has_nulls=False without scanning; actual NaN
        handling happens in the kernels, not the schema.
        """
        fields = {}
        columns = df.columns
        if columns.is_unique:
            # straight from the block manager: building a Series per column cost
            # ~1 ms per 16-column frame, on every df.lazy()
            # one LazyDtype per distinct (dtype, nulls): a wide frame repeats
            # a few dtypes (ClickBench's 105 columns: 105 -> 8 conversions)
            # (keyed by the dtype object: hashing an extension dtype is slow,
            # and the objects are alive for the whole loop)
            # (by block: those of NumPy hold several columns)
            types: list[Any] = [None] * len(columns)
            for block in df._mgr.blocks:
                lazy = _lazy_dtype_of(block.dtype, _cheap_has_nulls(block.values))
                for place in block.mgr_locs.as_array.tolist():
                    types[place] = lazy
            fields = dict(zip(column_names(columns), types, strict=True))
            return cls(fields, index_fields=_index_fields_from_index(df.index))
        for col in columns:
            ser = df[col]
            dtype = ser.dtype
            fields[str(col)] = LazyDtype.from_pandas_dtype(dtype, _cheap_has_nulls(ser))
        return cls(fields, index_fields=_index_fields_from_index(df.index))

    @classmethod
    def from_exprs(cls, exprs: tuple[Expr, ...], input_schema: Schema) -> Schema:
        """Build schema from expression list."""
        from pandas.lazy.type_inference import infer_expr_dtype

        fields = {}
        for expr in exprs:
            name = extract_output_name(expr)
            if name in fields:
                raise ValueError(
                    f"Duplicate output column name {name!r}; the lazy schema "
                    "cannot hold two columns with the same name (rename one "
                    "with .alias())."
                )
            dtype = infer_expr_dtype(expr._ir, input_schema)
            fields[name] = dtype
        given = input_schema.fields
        if [*fields.items()] == [*given.items()] and _not_compared(
            fields.values()
        ) == _not_compared(given.values()):
            return input_schema
        # A projection preserves the row index, so carry it through.
        return cls(fields, index_fields=dict(input_schema.index_fields))

    def with_columns(self, exprs: tuple[Expr, ...]) -> Schema:
        """Return schema with additional/replaced columns."""
        from pandas.lazy.type_inference import infer_expr_dtype

        fields = dict(self.fields)
        # A new expression may replace an existing column, but two new
        # expressions cannot both claim the same output name.
        new_names: set[str] = set()
        for expr in exprs:
            name = extract_output_name(expr)
            if name in new_names:
                raise ValueError(
                    f"Duplicate output column name {name!r}; the lazy schema "
                    "cannot hold two columns with the same name (rename one "
                    "with .alias())."
                )
            new_names.add(name)
            dtype = infer_expr_dtype(expr._ir, self)
            fields[name] = dtype
        return Schema(fields, index_fields=dict(self.index_fields))

    def __getitem__(self, name: str) -> LazyDtype:
        try:
            return self.fields[name]
        except KeyError:
            raise KeyError(
                f"Column {name!r} not found in schema. "
                f"Available: {list(self.fields.keys())}"
            ) from None

    def __contains__(self, name: str) -> bool:
        return name in self.fields

    def __iter__(self) -> Iterator[str]:
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def __repr__(self) -> str:
        fields_str = ", ".join(f"{k}: {v.category}" for k, v in self.fields.items())
        return f"Schema({{{fields_str}}})"
