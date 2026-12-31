from typing import (
    Literal,
    Self,
    overload,
)

import numpy as np

from pandas._typing import npt

class SwissMap:
    # NB: The base SwissMap class does _not_ actually have these methods;
    #  we are putting them here for the sake of mypy to avoid
    #  reproducing them in each subclass below.
    def __new__(cls, size_hint: int = ...) -> Self: ...
    def __len__(self) -> int: ...
    @property
    def capacity(self) -> int: ...
    @overload
    def unique(
        self,
        values: np.ndarray,  # np.ndarray[subclass-specific]
        *,
        return_inverse: Literal[False] = ...,
        mask: None = ...,
    ) -> np.ndarray: ...  # np.ndarray[subclass-specific]
    @overload
    def unique(
        self,
        values: np.ndarray,  # np.ndarray[subclass-specific]
        *,
        return_inverse: Literal[True],
        mask: None = ...,
    ) -> tuple[np.ndarray, npt.NDArray[np.intp]]: ...  # np.ndarray[subclass-specific]
    @overload
    def unique(
        self,
        values: np.ndarray,  # np.ndarray[subclass-specific]
        *,
        return_inverse: Literal[False] = ...,
        mask: npt.NDArray[np.bool_],
    ) -> tuple[
        np.ndarray,
        npt.NDArray[np.bool_],
    ]: ...  # np.ndarray[subclass-specific]
    def factorize(
        self,
        values: np.ndarray,  # np.ndarray[subclass-specific]
        na_sentinel: int = ...,
        na_value: object = ...,
        mask: npt.NDArray[np.bool_] | None = ...,
        ignore_na: bool = True,
    ) -> tuple[np.ndarray, npt.NDArray[np.intp]]: ...  # np.ndarray[subclass-specific]

class SwissInt8Map(SwissMap): ...
class SwissInt16Map(SwissMap): ...
class SwissInt32Map(SwissMap): ...
class SwissInt64Map(SwissMap): ...
class SwissUInt8Map(SwissMap): ...
class SwissUInt16Map(SwissMap): ...
class SwissUInt32Map(SwissMap): ...
class SwissUInt64Map(SwissMap): ...
class SwissFloat32Map(SwissMap): ...
class SwissFloat64Map(SwissMap): ...
class SwissComplex64Map(SwissMap): ...
class SwissComplex128Map(SwissMap): ...

# arr and values should have the dtype that the name says
def ismember_int8(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_int16(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_int32(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_int64(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_uint8(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_uint16(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_uint32(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_uint64(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_float32(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_float64(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.bool_]: ...
def ismember_complex64(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.bool_]: ...
def ismember_complex128(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.bool_]: ...

# Where each element of arr is in values, -1 if not; None unless values are
# unique and without NaN
def match_int8(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.intp] | None: ...
def match_int16(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.intp] | None: ...
def match_int32(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.intp] | None: ...
def match_int64(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.intp] | None: ...
def match_uint8(arr: np.ndarray, values: np.ndarray) -> npt.NDArray[np.intp] | None: ...
def match_uint16(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def match_uint32(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def match_uint64(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def match_float32(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def match_float64(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def match_complex64(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def match_complex128(
    arr: np.ndarray, values: np.ndarray
) -> npt.NDArray[np.intp] | None: ...
def value_count_int8(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_int16(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_int32(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_int64(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_uint8(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_uint16(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_uint32(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_uint64(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_float32(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_float64(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_complex64(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def value_count_complex128(
    values: np.ndarray,
    dropna: bool = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...
def duplicated_int8(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_int16(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_int32(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_int64(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_uint8(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_uint16(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_uint32(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_uint64(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_float32(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_float64(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_complex64(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def duplicated_complex128(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
