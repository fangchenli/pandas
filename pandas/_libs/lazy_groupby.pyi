from typing import Any

import numpy as np

def hash_string_col(
    offsets: np.ndarray,
    data: np.ndarray,
    acc: np.ndarray,
    acc2: np.ndarray,
    first: bool,
    lo: int,
    hi: int,
) -> None: ...
def string_prefix_keys(
    offsets: np.ndarray,
    data: np.ndarray,
    out: np.ndarray,
    lo: int,
    hi: int,
) -> None: ...
def hash_int_col(
    vals: np.ndarray,
    acc: np.ndarray,
    acc2: np.ndarray,
    first: bool,
    lo: int,
    hi: int,
) -> None: ...
def splitmix_i8(vals: np.ndarray, out: np.ndarray) -> None: ...
def splitmix_inplace(h: np.ndarray) -> None: ...
def mark_rows(rows: np.ndarray, marks: np.ndarray) -> None: ...
def number_marked(
    marks: np.ndarray,
    lo: int,
    hi: int,
    number: int,
    numbers: np.ndarray,
    rows: np.ndarray,
) -> None: ...
def numbers_of_groups(
    firsts: np.ndarray,
    counts: np.ndarray,
    numbers: np.ndarray,
    of_groups: np.ndarray,
    sizes: np.ndarray,
) -> None: ...
def codes_at_rows(
    records: np.ndarray,
    lo: int,
    hi: int,
    of_records: np.ndarray,
    of_groups: np.ndarray,
    codes: np.ndarray,
) -> None: ...
def bucket_factorize(
    records: np.ndarray, lo: int, hi: int, codes: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]: ...
def partition_by_key(
    keys: np.ndarray,
    n_buckets: int,
) -> tuple[np.ndarray, np.ndarray]: ...
def partition_counts(
    keys: np.ndarray,
    lo: int,
    hi: int,
    shift: int,
    counts: np.ndarray,
) -> None: ...
def scatter_hashes(
    h1: np.ndarray,
    h2: np.ndarray,
    lo: int,
    hi: int,
    shift: int,
    cur: np.ndarray,
    records: np.ndarray,
) -> None: ...
def count_small_keys(
    keys: np.ndarray,
    least: int,
    lo: int,
    hi: int,
    shift: int,
    counts: np.ndarray,
    wide: bool = ...,
) -> None: ...
def scatter_small_keys(
    keys: np.ndarray,
    least: int,
    lo: int,
    hi: int,
    shift: int,
    cur: np.ndarray,
    records: np.ndarray,
    wide: bool = ...,
) -> None: ...
def factorize_small_keys(
    records: np.ndarray,
    offsets: np.ndarray,
    first: int,
    last: int,
    codes: np.ndarray,
    keys: np.ndarray | None = ...,
) -> tuple[np.ndarray, np.ndarray]: ...
def codes_of_small_keys(
    records: np.ndarray,
    lo: int,
    hi: int,
    of_records: np.ndarray,
    of_groups: np.ndarray,
    codes: np.ndarray,
) -> None: ...
def first_appearance_codes(
    raw: np.ndarray,
    space: int,
) -> tuple[np.ndarray, int]: ...
def runs_nunique_i8(
    vals: np.ndarray,
    starts: np.ndarray,
    out: np.ndarray,
) -> None: ...
def sorted_run_starts_i8(
    keys: np.ndarray,
    out: np.ndarray,
) -> int: ...
def key_run_starts(
    ints: list[np.ndarray],
    strings: list[tuple[np.ndarray, np.ndarray]],
    lo: int,
    hi: int,
    out: np.ndarray,
) -> int: ...
def codes_of_runs(
    codes: np.ndarray, starts: np.ndarray, lo: int, hi: int, out: np.ndarray
) -> None: ...
def masked_run_sums(
    keys: np.ndarray,
    mask: np.ndarray,
    values: np.ndarray,
    lo: int,
    hi: int,
    reps: np.ndarray,
    sizes: np.ndarray,
    sums: np.ndarray,
) -> int: ...
def sorted_run_starts_rows_i8(
    keys: np.ndarray,
    rows: np.ndarray,
    lo: int,
    hi: int,
    out: np.ndarray,
) -> int: ...
def runs_nunique_rows_i8(
    vals: np.ndarray,
    rows: np.ndarray,
    lo: int,
    hi: int,
    starts: np.ndarray,
    out: np.ndarray,
) -> None: ...
def factorize_part_i8(
    keys: np.ndarray,
    part: int,
    n_parts: int,
    codes: np.ndarray,
    starts: np.ndarray | None = ...,
    n_rows: int = ...,
) -> tuple[np.ndarray, np.ndarray]: ...
def remap_rows_i8(
    keys: np.ndarray,
    start: int,
    stop: int,
    codes: np.ndarray,
    ranks: np.ndarray,
    bounds: np.ndarray,
) -> None: ...
def merge_ranks_of_run(
    rows: np.ndarray,
    bounds: np.ndarray,
    ranks: np.ndarray,
    run: int,
) -> None: ...
def pair_bucket_counts(
    gid: np.ndarray,
    vals: np.ndarray,
    keep: np.ndarray | None,
    start: int,
    stop: int,
    shift: int,
    counts: np.ndarray,
) -> None: ...
def pair_bucket_scatter(
    gid: np.ndarray,
    vals: np.ndarray,
    keep: np.ndarray | None,
    start: int,
    stop: int,
    shift: int,
    at: np.ndarray,
    pairs: np.ndarray,
) -> bool: ...
def pairs_nunique_run(
    pairs: np.ndarray,
    start: int,
    stop: int,
    out: np.ndarray,
) -> None: ...
def hash_pairs_distinct_part(
    acc: np.ndarray,
    acc2: np.ndarray,
    part: int,
    n_parts: int,
) -> int: ...
def values_nunique_raw_part(
    vals: np.ndarray,
    keep: np.ndarray | None,
    part: int,
    n_parts: int,
) -> int: ...
def pairs_nunique_part(
    gid: np.ndarray,
    vals: np.ndarray,
    keep: np.ndarray | None,
    k: int,
    part: int,
    n_parts: int,
    out: np.ndarray,
) -> None: ...
def runs_nunique_keep_i8(
    keys: np.ndarray,
    vals: np.ndarray,
    rows: np.ndarray | None,
    lo: int,
    hi: int,
    op: int,
    bound: int,
    out_keys: np.ndarray,
    out_counts: np.ndarray | None,
) -> int: ...
def runs_sum_f8(
    vals: np.ndarray,
    starts: np.ndarray,
    out: np.ndarray,
) -> bool: ...
def dense_count_chunk(
    keys: np.ndarray,
    lo: int,
    hi: int,
    kmin: int,
    selection: np.ndarray | None,
    counts: np.ndarray,
    order: np.ndarray,
) -> int: ...
def dense_count_merge(
    parts: list[Any],
    k0: int,
    k1: int,
    total: np.ndarray,
    owner: np.ndarray,
) -> None: ...
def strictly_increasing(
    a: np.ndarray,
    lo: int,
    hi: int,
) -> bool: ...
def dense_order_keep(
    order: np.ndarray,
    owner: np.ndarray,
    chunk: int,
    out: np.ndarray,
) -> int: ...
def dense_count_order(
    keys: np.ndarray,
    kmin: int,
    selection: np.ndarray | None,
    counts: np.ndarray,
    order: np.ndarray,
) -> int: ...
def dense_first_rows(keys: np.ndarray, kmin: int, span: int) -> np.ndarray: ...
def nondecreasing(a: np.ndarray) -> bool: ...
def first_row_of_codes(
    keys: np.ndarray, lo: int, hi: int, kmin: int, table: np.ndarray
) -> bool: ...
def codes_in_table(
    keys: np.ndarray,
    lo: int,
    hi: int,
    kmin: int,
    table: np.ndarray,
    out: np.ndarray,
) -> None: ...
def first_appearance_offset_codes(
    keys: np.ndarray, kmin: int, space: int
) -> tuple[np.ndarray, int, np.ndarray]: ...
def top_k_positions(
    values: np.ndarray, firsts: np.ndarray, k: int, largest: bool
) -> np.ndarray: ...
def first_rows_in_order(codes: np.ndarray, out: np.ndarray) -> int: ...
def grouped_int_sum(
    codes: np.ndarray,
    values: np.ndarray,
    lo: int,
    hi: int,
    out: np.ndarray,
    first: int = ...,
    others: bool = ...,
) -> None: ...
def grouped_float_sum(
    codes: np.ndarray,
    values: np.ndarray,
    lo: int,
    hi: int,
    out: np.ndarray,
    lost: np.ndarray,
    first: int = ...,
    others: bool = ...,
) -> None: ...
def grouped_row_count(
    codes: np.ndarray,
    lo: int,
    hi: int,
    out: np.ndarray,
    first: int = ...,
    others: bool = ...,
) -> None: ...
def hash_string_col_rows(
    offsets: np.ndarray,
    data: np.ndarray,
    rows: np.ndarray,
    acc: np.ndarray,
    acc2: np.ndarray,
    first: bool,
    lo: int,
    hi: int,
) -> None: ...
def running_group_count(codes: np.ndarray, out: np.ndarray) -> None: ...
def window_sums(
    codes: np.ndarray, values: np.ndarray, sums: np.ndarray, counts: np.ndarray, mean: bool
) -> None: ...
def window_extremes(
    codes: np.ndarray,
    values: np.ndarray,
    out: np.ndarray,
    counts: np.ndarray,
    want_max: bool,
) -> None: ...
def window_running(
    codes: np.ndarray, values: np.ndarray, out: np.ndarray, n_groups: int, kind: int
) -> None: ...
def whole_float_key_codes(
    values: np.ndarray, max_space: int
) -> tuple[np.ndarray, int] | None: ...
def window_shift_values(
    codes: np.ndarray,
    values: np.ndarray,
    n_groups: int,
    periods: int,
    out: np.ndarray,
    gap: np.ndarray,
) -> None: ...
def first_appearance_stepped_codes(
    ticks: np.ndarray, least: int, step: int, space: int
) -> tuple[np.ndarray, int, np.ndarray] | None: ...
