import numpy as np

def ends(
    values: np.ndarray,  # const number_t[::1]
    lo: int,
    hi: int,
) -> tuple[int, int] | None: ...
def append(
    values: np.ndarray,  # const number_t[::1]
    words: np.ndarray,  # uint64_t[::1]
    lo: int,
    hi: int,
    bits: int,
    least: int,
    most: int,
    descending: bool,
) -> None: ...
def count_parts(
    words: np.ndarray,  # const uint64_t[::1]
    lo: int,
    hi: int,
    part_bits: int,
    counts: np.ndarray,  # int64_t[::1]
) -> None: ...
def to_parts(
    words: np.ndarray,  # const uint64_t[::1]
    lo: int,
    hi: int,
    part_bits: int,
    places: np.ndarray,  # int64_t[::1]
    out_words: np.ndarray,  # uint64_t[::1]
    out_rows: np.ndarray,  # uint32_t[::1]
) -> None: ...
def mark_first(
    words: np.ndarray,  # const uint64_t[::1]
    rows: np.ndarray,  # const uint32_t[::1]
    starts: np.ndarray,  # const int64_t[::1]
    lo: int,
    hi: int,
    first: np.ndarray,  # uint8_t[::1]
) -> None: ...
