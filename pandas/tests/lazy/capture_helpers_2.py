"""What ``capture_helpers`` calls in turn."""

from pandas import concat


def stacked(frames):
    return concat(list(frames), ignore_index=True)
