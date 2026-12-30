from typing import Any

import numpy as np

def range_sel_i8(
    vals: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    a: int,
    b: int,
    out: np.ndarray,  # intp_t[::1]
) -> int: ...
def range_sel_f8(
    vals: np.ndarray,  # const double[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    a: float,
    b: float,
    a_strict: bool,
    b_strict: bool,
    out: np.ndarray,  # intp_t[::1]
) -> int: ...
def code_sel(
    codes: np.ndarray,  # const uint8_t[::1]
    table: np.ndarray,  # const uint8_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    out: np.ndarray,  # intp_t[::1]
) -> int: ...
def mask_sel(
    mask: np.ndarray,  # const uint8_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    out: np.ndarray,  # intp_t[::1]
) -> int: ...
def pack2(
    k1: np.ndarray,  # const int64_t[::1]
    k2: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    lo1: int,
    span1: int,
    lo2: int,
    span2: int,
    out: np.ndarray,  # int64_t[::1]
) -> None: ...
def probe_dense(
    keys: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    pos: np.ndarray,  # const int32_t[::1]
    kmin: int,
    out_sel: np.ndarray,  # intp_t[::1]
    out_pos: np.ndarray,  # intp_t[::1]
    out_right: np.ndarray,  # intp_t[::1]
) -> int: ...
def probe_unique(
    keys: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    slots: np.ndarray,  # const int64_t[::1]
    out_sel: np.ndarray,  # intp_t[::1]
    out_pos: np.ndarray,  # intp_t[::1]
    out_right: np.ndarray,  # intp_t[::1]
) -> int: ...
def probe_multi(
    keys: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    slots: np.ndarray,  # const int64_t[::1]
    counts: np.ndarray,  # const int64_t[::1]
    offsets: np.ndarray,  # const int64_t[::1]
    group_rows: np.ndarray,  # const int64_t[::1]
    out_sel: np.ndarray,  # intp_t[::1]
    out_pos: np.ndarray,  # intp_t[::1]
    out_right: np.ndarray,  # intp_t[::1]
) -> int: ...
def sparse_build(
    keys: np.ndarray,  # const int64_t[::1]
    kmin: int,
    pos: np.ndarray,  # int32_t[::1]
    slot_lo: int = ...,
    slot_hi: int = ...,
) -> bool: ...
def probe_sparse(
    keys: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    pos: np.ndarray,  # const int32_t[::1]
    kmin: int,
    build_keys: np.ndarray,  # const int64_t[::1]
    out_sel: np.ndarray,  # intp_t[::1]
    out_pos: np.ndarray,  # intp_t[::1]
    out_right: np.ndarray,  # intp_t[::1]
) -> int: ...
def key_span(a: np.ndarray) -> tuple[int, int]: ...
def key_slots(
    a: np.ndarray, lo: int, span: int, comp: np.ndarray, first: bool
) -> None: ...
def slot_groups(comp: np.ndarray, total: int) -> np.ndarray: ...
def slot_sums(
    comp: np.ndarray, columns: list[np.ndarray], present: np.ndarray, total: int
) -> list[np.ndarray] | None: ...
def fill_parts(parts: list[np.ndarray], out: np.ndarray, start: int) -> None: ...
def minmax_i8(a: np.ndarray) -> tuple[int, int]: ...
def member_build_range(
    keys: np.ndarray,  # const int64_t[::1]
    kmin: int,
    lo: int,
    hi: int,
    table: np.ndarray,  # uint8_t[::1]
    clear: bool = ...,
) -> bool: ...
def probe_member(
    keys: np.ndarray,  # const int64_t[::1]
    sel: np.ndarray | None,  # const intp_t[::1]
    lo: int,
    n: int,
    table: np.ndarray,  # const uint8_t[::1]
    kmin: int,
    out_sel: np.ndarray,  # intp_t[::1]
    out_pos: np.ndarray,  # intp_t[::1]
) -> int: ...
def member_table(
    pieces: list[np.ndarray],  # const int64_t[::1] each
    max_slots: int,
) -> tuple[np.ndarray, int] | None: ...
def pieces_bounds(
    pieces: list[np.ndarray],  # const int64_t[::1] each
) -> tuple[int, int]: ...
def member_pieces_range(
    pieces: list[np.ndarray],  # const int64_t[::1] each
    kmin: int,
    lo: int,
    hi: int,
    table: np.ndarray,  # uint8_t[::1]
) -> bool: ...
def _set_simd(enable: bool) -> None: ...
def slot_mins(
    comp: np.ndarray,
    values: np.ndarray,
    present: np.ndarray,
    total: int,
) -> np.ndarray: ...
def is_ascending_i8(
    a: np.ndarray,
) -> bool: ...
def rank_bucket_counts(
    rank: np.ndarray,
    lo: int,
    hi: int,
    base: int,
    shift: int,
    counts: np.ndarray,
) -> None: ...
def rank_bucket_scatter(
    rank: np.ndarray,
    lo: int,
    hi: int,
    base: int,
    shift: int,
    at: np.ndarray,
    out_rank: np.ndarray,
    out_pos: np.ndarray,
) -> None: ...
def rank_sort_buckets(
    by_rank: np.ndarray,
    by_pos: np.ndarray,
    firsts: np.ndarray,
    sizes: np.ndarray,
    first: int,
    last: int,
    rest: list[Any],
    lows: np.ndarray,
    radices: np.ndarray,
    order: np.ndarray,
) -> None: ...
def strictly_ascending_through(
    a: np.ndarray,
    order: np.ndarray,
) -> bool: ...

class StoredKeys:
    def __init__(
        self,
        pieces: list[tuple[np.ndarray, np.ndarray | None, int]],
        missing: int,
        nowhere: int,
    ) -> None: ...
    def __len__(self) -> int: ...
    def load(
        self, sel: np.ndarray | None, lo: int, n: int, out: np.ndarray
    ) -> None: ...
    def mark(self, lo: int, hi: int, low: int, table: np.ndarray) -> None: ...
    def marked(
        self, lo: int, hi: int, low: int, table: np.ndarray, out: np.ndarray
    ) -> None: ...

class StoredWords(StoredKeys):
    def add(self, column: StoredKeys, least: int, width: int) -> None: ...
    def ends(self, words: np.ndarray) -> list[tuple[int, int]] | None: ...
    def narrow(self, ends: list[tuple[int, int]]) -> None: ...

class StoredRange(StoredKeys):
    def __init__(
        self,
        pieces: list[tuple[np.ndarray, np.ndarray | None, int]],
        least: float,
        most: float,
        least_strict: bool = ...,
        most_strict: bool = ...,
        absent: bool = ...,
    ) -> None: ...
    def keep(self, sel: np.ndarray | None, lo: int, n: int, out: np.ndarray) -> int: ...

class MorselScratch:
    def __init__(self, n_probes: int, rows: int = ...) -> None: ...

class MorselProgram:
    @property
    def step_count(self) -> int: ...
    def add_empty(self) -> None: ...
    def add_range_i8(self, vals: np.ndarray, lo: int, hi: int) -> None: ...
    def add_range_f8(
        self,
        vals: np.ndarray,
        a: float,
        b: float,
        a_strict: bool,
        b_strict: bool,
    ) -> None: ...
    def add_code(self, codes: np.ndarray, table: np.ndarray) -> None: ...
    def add_stored(self, test: StoredRange) -> None: ...
    def add_probe_empty(
        self,
        k1: np.ndarray | StoredKeys,
        k2: np.ndarray | StoredKeys | None,
        pack: tuple[int, int, int, int] | None,
        carry: bool,
    ) -> None: ...
    def add_probe_member(
        self,
        k1: np.ndarray | StoredKeys,
        k2: np.ndarray | StoredKeys | None,
        pack: tuple[int, int, int, int] | None,
        carry: bool,
        table: np.ndarray,
        kmin: int,
    ) -> None: ...
    def add_probe_dense(
        self,
        k1: np.ndarray | StoredKeys,
        k2: np.ndarray | StoredKeys | None,
        pack: tuple[int, int, int, int] | None,
        carry: bool,
        pos: np.ndarray,
        kmin: int,
    ) -> None: ...
    def add_probe_sparse(
        self,
        k1: np.ndarray | StoredKeys,
        k2: np.ndarray | StoredKeys | None,
        pack: tuple[int, int, int, int] | None,
        carry: bool,
        pos: np.ndarray,
        kmin: int,
        build_keys: np.ndarray,
    ) -> None: ...
    def add_probe_unique(
        self,
        k1: np.ndarray | StoredKeys,
        k2: np.ndarray | StoredKeys | None,
        pack: tuple[int, int, int, int] | None,
        carry: bool,
        slots: np.ndarray,
    ) -> None: ...
    def add_probe_multi(
        self,
        k1: np.ndarray | StoredKeys,
        k2: np.ndarray | StoredKeys | None,
        pack: tuple[int, int, int, int] | None,
        carry: bool,
        slots: np.ndarray,
        counts: np.ndarray,
        offsets: np.ndarray,
        group_rows: np.ndarray,
    ) -> None: ...
    def set_post(
        self,
        compare: int,
        left: np.ndarray,
        left_probe: int,
        left_below: np.ndarray | None,
        right: np.ndarray,
        right_probe: int,
        right_below: np.ndarray | None,
    ) -> None: ...
    def run(
        self,
        rows: np.ndarray | None,
        lo: int,
        hi: int,
        order: np.ndarray,
        scratch: MorselScratch,
    ) -> tuple[int, np.ndarray | None, list[np.ndarray], list[int]]: ...
