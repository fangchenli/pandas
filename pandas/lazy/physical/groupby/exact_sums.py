"""Totals of floats with what rounding has added to them (``lazy_sums.pxd``), so that
the totals of several threads come out as those of one."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


def exact_total(parts: Sequence[np.ndarray]) -> np.ndarray:
    """The totals of all ``parts``, each of which has two rows: totals and lost."""
    totals, lost = parts[0]
    if len(parts) == 1:
        return totals
    with np.errstate(invalid="ignore"):
        for more, more_lost in parts[1:]:
            both = totals + more
            part = both - totals
            # (Knuth's: what ``both`` lacks, whichever of the two is larger)
            lacks = (totals - (both - part)) + (more - part)
            lost = lost + more_lost - lacks
            totals = both
    # (infinite totals have nothing that they lost)
    return totals - np.where(np.isfinite(lost), lost, 0.0)
