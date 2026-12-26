import numpy as np

def fused_filter_aggs(
    i64_cols: list[np.ndarray],
    i64_lo: np.ndarray,
    i64_hi: np.ndarray,
    f64_cols: list[np.ndarray],
    f64_lo: np.ndarray,
    f64_hi: np.ndarray,
    agg_kinds: np.ndarray,
    agg_a: list[np.ndarray],
    agg_b: list[np.ndarray | None],
    start: int,
    end: int,
) -> tuple[np.ndarray, int]: ...
def fused_filter_group_aggs(
    i64_cols: list[np.ndarray],
    i64_lo: np.ndarray,
    i64_hi: np.ndarray,
    f64_cols: list[np.ndarray],
    f64_lo: np.ndarray,
    f64_hi: np.ndarray,
    agg_kinds: np.ndarray,
    agg_a: list[np.ndarray | None],
    agg_b: list[np.ndarray | None],
    agg_c: list[np.ndarray | None],
    codes: np.ndarray | None,
    n_groups: int,
    start: int,
    end: int,
    key_bytes: list[np.ndarray] | None = ...,
    key_cards: np.ndarray | None = ...,
    key_luts: list[np.ndarray] | None = ...,
    exact: bool = ...,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def byte_histogram(values: np.ndarray) -> np.ndarray: ...  # const uint8_t[::1]
def range_mask_i8(
    vals: np.ndarray,
    start: int,
    end: int,
    lo: int,
    hi: int,
    out: np.ndarray,
) -> None: ...
def range_mask_f8(
    vals: np.ndarray,
    start: int,
    end: int,
    lo: float,
    hi: float,
    lo_strict: bool,
    hi_strict: bool,
    out: np.ndarray,
) -> None: ...
def range_rows_i8(
    vals: np.ndarray,
    start: int,
    end: int,
    lo: int,
    hi: int,
    out: np.ndarray,
) -> int: ...
def range_rows_f8(
    vals: np.ndarray,
    start: int,
    end: int,
    lo: float,
    hi: float,
    lo_strict: bool,
    hi_strict: bool,
    out: np.ndarray,
) -> int: ...
def range_code_rows_i8(
    vals: np.ndarray,
    start: int,
    end: int,
    lo: int,
    hi: int,
    codes: np.ndarray,
    table: np.ndarray,
    out: np.ndarray,
) -> int: ...
def range_code_rows_f8(
    vals: np.ndarray,
    start: int,
    end: int,
    lo: float,
    hi: float,
    lo_strict: bool,
    hi_strict: bool,
    codes: np.ndarray,
    table: np.ndarray,
    out: np.ndarray,
) -> int: ...
def compare_count_i8(
    a: np.ndarray,
    b: np.ndarray,
    start: int,
    end: int,
    op: int,
    nat: bool,
) -> int: ...
def compare_keep_rows_i8(
    a: np.ndarray,
    b: np.ndarray,
    rows: np.ndarray,
    start: int,
    end: int,
    op: int,
    nat: bool,
    out: np.ndarray,
) -> int: ...
def compare_rows_i8(
    a: np.ndarray,
    b: np.ndarray,
    start: int,
    end: int,
    op: int,
    nat: bool,
    out: np.ndarray,
    at: int,
) -> int: ...
def simd_available() -> bool: ...
def use_simd(enable: bool | None = ...) -> bool: ...
def floor_ticks(
    ticks: np.ndarray,
    step: int,
    out: np.ndarray,
    start: int,
    stop: int,
) -> None: ...
def clock_field(
    ticks: np.ndarray,
    step: int,
    modulus: int,
    out: np.ndarray,
    start: int,
    stop: int,
) -> int: ...
def stepped_slots(
    ticks: np.ndarray,
    least: int,
    step: int,
    out: np.ndarray,
) -> bool: ...
def conjunction_mask(
    cols: list[np.ndarray],
    kinds: np.ndarray,
    ops: np.ndarray,
    ilits: np.ndarray,
    dlits: np.ndarray,
    as_double: np.ndarray,
    out: np.ndarray,
    start: int,
    stop: int,
    piece: int = ...,
    every: int = ...,
) -> None: ...
def codes_mask(
    codes: np.ndarray,  # const int32_t[::1]
    table: np.ndarray,  # const uint8_t[::1]
    out: np.ndarray,  # uint8_t[::1]
    narrow: bool,
) -> None: ...
def mask_rows(
    mask: np.ndarray,
    start: int,
    stop: int,
    out: np.ndarray,
    at: int,
) -> int: ...
def valid_rows(
    rows: np.ndarray, valid: np.ndarray | None, offset: int, first: int
) -> int: ...
def float_total(
    values: np.ndarray, valid: np.ndarray | None, offset: int
) -> tuple[float, int]: ...
