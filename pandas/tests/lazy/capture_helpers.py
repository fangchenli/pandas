"""Functions in a module of their own, which captured code calls."""

import pandas as pd
from pandas.tests.lazy import capture_helpers_2

TABLE = pd.DataFrame({"city": ["Rome"], "country": ["Italy"]})


def parsed(orders):
    return orders.assign(day=pd.to_datetime(orders["day"]))


def stacked(*frames):
    return capture_helpers_2.stacked(frames)


def with_country(orders):
    return orders.merge(TABLE, on="city")
