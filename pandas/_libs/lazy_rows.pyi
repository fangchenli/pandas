from typing import TypeAlias

import numpy as np

# Arrow's bits of the rows with a value, and the place of the first row's
_Valid: TypeAlias = tuple[np.ndarray, int]

def hash_column(values: np.ndarray, hashes: np.ndarray, lo: int, hi: int) -> None: ...
def float_hashes(values: np.ndarray, missing: int, out: np.ndarray) -> None: ...
def mark_first_rows(
    columns: list[np.ndarray],
    hashes: np.ndarray,
    part: int,
    n_parts: int,
    first: np.ndarray,
) -> None: ...
def rank_groups(
    codes: np.ndarray,
    keys: np.ndarray,
    method: int,
    lo: int,
    hi: int,
    out: np.ndarray,
) -> None: ...
def text_ranges(
    offsets: np.ndarray,
    data: np.ndarray,
    cut_at: np.ndarray,
    cuts: np.ndarray,
    out: np.ndarray,
    lo: int,
    hi: int,
) -> None: ...
def range_parts(
    values: np.ndarray, low: int, width: int, n_parts: int
) -> np.ndarray: ...
def read_pieces(
    fd: int, places: np.ndarray, sizes: np.ndarray, out: np.ndarray
) -> int: ...
def ranges_of(
    values: np.ndarray, bounds: np.ndarray, out: np.ndarray, lo: int, hi: int
) -> None: ...
def number_keys(
    keys: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def halved(values: np.ndarray, out: np.ndarray) -> bool: ...
def add_at_keys(
    keys: np.ndarray,
    low: int,
    lo: int,
    hi: int,
    selection: np.ndarray | None,
    steps: list[tuple[int, np.ndarray, np.ndarray | None]],
) -> None: ...
def smallest_and_largest(
    values: np.ndarray, valid: _Valid | None, lo: int, hi: int
) -> tuple[int, int] | None: ...
def aggregate_at_places(
    keys: list[tuple[np.ndarray, _Valid | None, int, int, int, int]],
    steps: list[tuple[int, np.ndarray, np.ndarray, _Valid | None]],
    lo: int,
    hi: int,
    selection: np.ndarray | None,
    rows: np.ndarray,
    first: np.ndarray,
    before: int = 0,
) -> bool: ...
def merge_places(
    steps: list[tuple[int, list[np.ndarray]]],
    rows: list[np.ndarray],
    first: list[np.ndarray],
    lo: int,
    hi: int,
) -> None: ...
def places_of_rows(
    keys: list[tuple[np.ndarray, _Valid | None, int, int, int, int]],
    selection: np.ndarray | None,
    shift: int,
    out: np.ndarray,
    counts: np.ndarray,
) -> bool: ...
def rows_by_places(
    places: np.ndarray,
    shift: int,
    lo: int,
    hi: int,
    starts: np.ndarray,
    out_places: np.ndarray,
    out_rows: np.ndarray,
) -> None: ...
def aggregate_rows_at_places(
    places: np.ndarray,
    chosen: np.ndarray,
    low: int,
    steps: list[tuple[int, np.ndarray, np.ndarray, _Valid | None]],
    n_rows: int,
    rows: np.ndarray,
    first: np.ndarray,
) -> None: ...
def take_groups(
    rows: np.ndarray, columns: list[tuple[np.ndarray, np.ndarray]], start: int
) -> int: ...
def pack_column(
    values: np.ndarray,
    missing: np.ndarray | None,
    nan_is_missing: bool,
    scale: int,
    unit: int,
    low: int,
    width: int,
    step: int,
    keys: np.ndarray,
) -> None: ...
def unseen_rows(keys: np.ndarray, slots: np.ndarray, out: np.ndarray) -> int: ...
def enter_keys(
    keys: np.ndarray,
    slots: np.ndarray,
    counts: np.ndarray,
    lo: int,
    hi: int,
    added: np.ndarray | None = ...,
) -> bool: ...
def set_key_bits(keys: np.ndarray, bits: np.ndarray, out: np.ndarray) -> int: ...
def rows_with_bits(keys: np.ndarray, bits: np.ndarray, out: np.ndarray) -> int: ...
def add_to_groups(
    keys: np.ndarray,
    chosen: np.ndarray | None,
    regions: list[np.ndarray],
    sizes: np.ndarray,
    counts: np.ndarray,
    most: np.ndarray,
    lo: int,
    hi: int,
    width: int,
    steps: list[tuple[int, int, np.ndarray | None]],
    out: np.ndarray,
) -> int: ...
def rows_by_region(
    keys: np.ndarray,
    chosen: np.ndarray | None,
    start: int,
    cuts: np.ndarray,
    out: np.ndarray,
) -> np.ndarray: ...
def move_groups(
    region: np.ndarray,
    size: int,
    into: np.ndarray,
    new_size: int,
    width: int,
    words: int = ...,
) -> None: ...
def read_field(
    region: np.ndarray, width: int, offset: int, at: np.ndarray, out: np.ndarray
) -> None: ...
def values_of_codes(codes: np.ndarray, of_code: np.ndarray, out: np.ndarray) -> None: ...
def put_objects(
    places: np.ndarray, low: int, table: np.ndarray, out: np.ndarray, start: int
) -> None: ...
def first_of_groups(
    codes: np.ndarray, order: np.ndarray, k: int, n_groups: int, out: np.ndarray
) -> None: ...
def object_addresses(values: np.ndarray) -> np.ndarray: ...
def numbers_of_dates(values: np.ndarray) -> np.ndarray | None: ...
def distinct_in_order(rows: np.ndarray, lo: int, hi: int) -> int: ...
def left_join_rows(
    left: np.ndarray,
    right: np.ndarray,
    first: int,
    last: int,
    lo: int,
    hi: int,
    out_left: np.ndarray,
    out_right: np.ndarray,
) -> None: ...
