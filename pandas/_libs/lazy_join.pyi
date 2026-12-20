import numpy as np

def build_join_table_i8(
    keys: np.ndarray,  # const int64_t[::1]
) -> tuple[
    np.ndarray,  # slots      int64, interleaved (key, gid) pairs
    np.ndarray,  # slots again (the former slot_gid position)
    np.ndarray,  # counts     int64 (per group)
    np.ndarray,  # offsets    int64 (per group, +1)
    np.ndarray,  # group_rows int64 (right rows, grouped, right order)
]: ...
def probe_count_chunk(
    keys: np.ndarray,  # const int64_t[::1]
    lo: int,
    hi: int,
    slot_key: np.ndarray,
    slot_gid: np.ndarray,
    counts: np.ndarray,
) -> int: ...
def probe_fill_chunk(
    keys: np.ndarray,  # const int64_t[::1]
    lo: int,
    hi: int,
    slot_key: np.ndarray,
    slot_gid: np.ndarray,
    counts: np.ndarray,
    offsets: np.ndarray,
    group_rows: np.ndarray,
    out_left: np.ndarray,  # int64_t[::1]
    out_right: np.ndarray,  # int64_t[::1]
    out_start: int,
) -> None: ...
def dense_build_i8(
    keys: np.ndarray,  # const int64_t[::1]
    kmin: int,
    span: int,
) -> np.ndarray | None: ...  # int32 positions, None if keys repeat
def dense_build_range_i8(
    keys: np.ndarray,
    kmin: int,
    lo: int,
    hi: int,
    pos: np.ndarray,
) -> bool: ...
def dense_probe_chunk(
    keys: np.ndarray,  # const int64_t[::1]
    lo: int,
    hi: int,
    pos: np.ndarray,  # const int32_t[::1]
    kmin: int,
    out_left: np.ndarray,  # int64_t[::1]
    out_right: np.ndarray,  # int64_t[::1]
) -> int: ...
def dense_probe_count(
    keys: np.ndarray,  # const int64_t[::1]
    pos: np.ndarray,  # const int32_t[::1]
    kmin: int,
) -> int: ...
def probe_unique_chunk(
    keys: np.ndarray,  # const int64_t[::1]
    lo: int,
    hi: int,
    slots: np.ndarray,  # const int64_t[::1]
    out_left: np.ndarray,  # int64_t[::1]
    out_right: np.ndarray,  # int64_t[::1]
) -> int: ...
def dense_member_chunk(
    keys: np.ndarray,
    lo: int,
    hi: int,
    kmin: int,
    table: np.ndarray,
    out: np.ndarray,
) -> None: ...
def region_counts(
    keys: np.ndarray,
    lo: int,
    hi: int,
    mask: int,
    shift: int,
    counts: np.ndarray,
) -> None: ...
def region_scatter(
    keys: np.ndarray,
    lo: int,
    hi: int,
    mask: int,
    shift: int,
    at: np.ndarray,
    rows: np.ndarray,
    listed: np.ndarray,
) -> None: ...
def region_insert(
    listed: np.ndarray,
    rows: np.ndarray,
    firsts: np.ndarray,
    r0: int,
    r1: int,
    width: int,
    slots: np.ndarray,
    spill: np.ndarray,
    placed: np.ndarray,
    repeats: np.ndarray,
    spilled: np.ndarray,
) -> None: ...
def spill_insert(
    listed: np.ndarray,
    rows: np.ndarray,
    spill: np.ndarray,
    a: int,
    b: int,
    slots: np.ndarray,
) -> int: ...
def region_group(
    listed: np.ndarray,
    firsts: np.ndarray,
    r0: int,
    r1: int,
    width: int,
    bases: np.ndarray,
    slots: np.ndarray,
    gid: np.ndarray,
    counts: np.ndarray,
) -> None: ...
def spill_group(
    listed: np.ndarray,
    spill: np.ndarray,
    a: int,
    b: int,
    base: int,
    slots: np.ndarray,
    gid: np.ndarray,
    counts: np.ndarray,
) -> int: ...
def region_fill(
    rows: np.ndarray,
    gid: np.ndarray,
    a: int,
    b: int,
    cursor: np.ndarray,
    group_rows: np.ndarray,
) -> None: ...
def partition_by_bucket(
    keys: np.ndarray,
    n_buckets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def join_gather_bucket_rm(
    lkeys: np.ndarray,
    lrows: np.ndarray,
    llo: int,
    lhi: int,
    rkeys: np.ndarray,
    rrows: np.ndarray,
    rlo: int,
    rhi: int,
    rpay: np.ndarray,
    out: np.ndarray,
    out_lrow: np.ndarray,
) -> int: ...
