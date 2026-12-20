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
