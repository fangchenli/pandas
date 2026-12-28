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
        self,
        width: int,
        pieces: list[tuple[Any, Any | None, int, int]],
        data: list[Any | None] | None = ...,
    ) -> None: ...
    def take(
        self, rows: np.ndarray, out: np.ndarray, out_valid: np.ndarray
    ) -> int: ...
    def find_texts(
        self,
        rows: np.ndarray,
        places: np.ndarray,
        ends: np.ndarray,
        out_valid: np.ndarray,
    ) -> tuple[int, int]: ...
    def copy_texts(
        self, places: np.ndarray, ends: np.ndarray, start: int, out: np.ndarray
    ) -> None: ...
