import numpy as np

AND: int
OR: int

class ColumnTest:
    def __init__(
        self,
        pieces: list[tuple[np.ndarray, np.ndarray | None, int]],
        comparison: str,
        other: float | np.ndarray,
    ) -> None: ...

def run_tests(
    tests: list[ColumnTest], steps: list[int], start: int, stop: int, out: np.ndarray
) -> None: ...
def choose(
    condition: np.ndarray,  # const uint8_t[::1]
    value: np.ndarray,  # const int64_t[::1]
    other: np.ndarray,  # const int64_t[::1]
    out: np.ndarray,  # int64_t[::1]
) -> None: ...
