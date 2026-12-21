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
def simd_available() -> bool: ...
def use_simd(enable: bool | None = ...) -> bool: ...
def utf8_char_lengths(
    offsets: np.ndarray,  # const int64_t[::1]
    data: np.ndarray,  # const uint8_t[::1]
    start: int,
    stop: int,
    out: np.ndarray,  # int64_t[::1]
) -> None: ...
