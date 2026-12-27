from typing import Any

import numpy as np

def fill_missing(
    valid: np.ndarray, offset: int, out: np.ndarray, fill: float
) -> None: ...
def copy_integers(
    values: np.ndarray,
    valid: np.ndarray,
    offset: int,
    fill: int,
    out: np.ndarray,
) -> None: ...

class Pieces:
    def __init__(
        self, width: int, pieces: list[tuple[Any, Any | None, int, int]]
    ) -> None: ...
    def take(
        self, rows: np.ndarray, out: np.ndarray, out_valid: np.ndarray
    ) -> int: ...
