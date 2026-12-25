from datetime import tzinfo

import numpy as np

def zone_periods(tz: tzinfo) -> tuple[np.ndarray, np.ndarray, bool] | None: ...
def shift_by_period(
    times: np.ndarray,
    starts: np.ndarray,
    shifts: np.ndarray,
    places: np.ndarray,
    origin: int,
    width: int,
    low: int,
    high: int,
    out: np.ndarray,
    lo: int,
    hi: int,
) -> int: ...
