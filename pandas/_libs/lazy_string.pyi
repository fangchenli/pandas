import numpy as np

def literal_chain_match(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    literals: list[bytes],
    start: int,
    stop: int,
    out: np.ndarray,  # uint8_t[::1]
    dotted: bool,
) -> None: ...
def literals_equal_masked(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    literals: list[bytes],
    start: int,
    stop: int,
    mask: np.ndarray,  # uint8_t[::1]
    dense: bool,
) -> None: ...
def lookup_u8(
    codes: np.ndarray,  # const uint8_t[::1]
    start: int,
    stop: int,
    table: np.ndarray,  # const uint8_t[::1]
    out: np.ndarray,  # uint8_t[::1]
) -> None: ...
def codes_of_texts(
    offsets: np.ndarray,  # const int32_t[::1] | const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    valid: np.ndarray,  # const uint8_t[::1]
    first: int,
    start: int,
    stop: int,
    known_offsets: np.ndarray,  # const int64_t[::1]
    known_data: np.ndarray,  # const uint8_t[::1]
    out: np.ndarray,  # uint8_t[::1]
) -> int: ...
def simd_available() -> bool: ...
def use_simd(enable: bool | None = ...) -> bool: ...
def utf8_char_lengths(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    start: int,
    stop: int,
    out: np.ndarray,  # int64_t[::1]
) -> None: ...
def head_program_match(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    start: int,
    stop: int,
    prog: np.ndarray,  # const int32_t[::1]
    sets: np.ndarray,  # const uint8_t[::1]
    caps: np.ndarray,  # int64_t[:, ::1]
    state: np.ndarray,  # int8_t[::1]
    budget: int,
) -> None: ...
def head_program_fill(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    start: int,
    stop: int,
    state: np.ndarray,  # const int8_t[::1]
    caps: np.ndarray,  # const int64_t[:, ::1]
    pieces: np.ndarray,  # const int32_t[::1]
    literals: np.ndarray,  # const uint8_t[::1]
    literal_offsets: np.ndarray,  # const int64_t[::1]
    out_offsets: np.ndarray,  # const int64_t[::1]
    out: np.ndarray,  # uint8_t[::1]
) -> None: ...
def grouped_text_extreme(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    valid: np.ndarray,  # const uint8_t[::1]
    codes: np.ndarray,  # const int64_t[::1]
    start: int,
    stop: int,
    row_base: int,
    best: np.ndarray,  # int64_t[::1]
    best_ptr: np.ndarray,  # uint64_t[::1]
    best_len: np.ndarray,  # int64_t[::1]
    want_max: bool,
) -> None: ...
def merge_text_extremes(
    best: np.ndarray,  # int64_t[:, ::1]
    best_ptr: np.ndarray,  # const uint64_t[:, ::1]
    best_len: np.ndarray,  # const int64_t[:, ::1]
    want_max: bool,
) -> None: ...
def first_texts(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    rows: np.ndarray,  # const int64_t[::1]
    k: int,
) -> np.ndarray: ...  # int64
def compare_texts(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    rows: np.ndarray,  # const int64_t[::1]
    with_row: int,
    out: np.ndarray,  # int8_t[::1]
) -> None: ...
def size_of_codes(
    offsets: np.ndarray,  # const int64_t[::1]
    codes: np.ndarray,  # const int32_t[::1]
    valid: np.ndarray,  # const uint8_t[::1]
) -> int: ...
def texts_of_codes(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    codes: np.ndarray,  # const int32_t[::1]
    valid: np.ndarray,  # const uint8_t[::1]
    out_offsets: np.ndarray,  # int64_t[::1]
    out: np.ndarray,  # uint8_t[::1]
    start: int,
    stop: int,
) -> None: ...
def words_of_texts(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    rows: np.ndarray,  # const int64_t[::1]
    depth: int,
    out: np.ndarray,  # uint64_t[::1]
    lo: int,
    hi: int,
) -> int: ...
