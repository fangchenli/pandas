import numpy as np

class TextColumn:
    n: int
    def __init__(
        self,
        offsets: np.ndarray,
        data: np.ndarray,
        valid: np.ndarray | None = ...,
        valid_from: int = ...,
    ) -> None: ...

class TextTable:
    def __init__(
        self, column: TextColumn, slots: np.ndarray, own_null: int, found_null: int
    ) -> None: ...
    def insert(self, lo: int, hi: int, out: np.ndarray) -> None: ...
    def find(self, other: TextColumn, lo: int, hi: int, out: np.ndarray) -> None: ...
