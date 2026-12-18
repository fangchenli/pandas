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
