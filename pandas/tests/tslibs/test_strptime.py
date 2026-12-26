from datetime import (
    UTC,
    datetime,
)

import numpy as np
import pytest

from pandas._libs.tslibs.dtypes import NpyDatetimeUnit
from pandas._libs.tslibs.strptime import array_strptime

import pandas as pd
import pandas._testing as tm

creso_infer = NpyDatetimeUnit.NPY_FR_GENERIC.value


class TestArrayStrptimeResolutionInference:
    def test_array_strptime_resolution_all_nat(self):
        arr = np.array([pd.NaT, np.nan], dtype=object)

        fmt = "%Y-%m-%d %H:%M:%S"
        res, _ = array_strptime(arr, fmt=fmt, utc=False, creso=creso_infer)
        assert res.dtype == "M8[s]"

        res, _ = array_strptime(arr, fmt=fmt, utc=True, creso=creso_infer)
        assert res.dtype == "M8[s]"

    @pytest.mark.parametrize("tz", [None, UTC])
    def test_array_strptime_resolution_inference_homogeneous_strings(self, tz):
        dt = datetime(2016, 1, 2, 3, 4, 5, 678900, tzinfo=tz)
        dt0 = dt.replace(microsecond=0)

        fmt = "%Y-%m-%d %H:%M:%S"
        dtstr = dt.strftime(fmt)
        arr = np.array([dtstr] * 3, dtype=object)
        expected = np.array([dt0.replace(tzinfo=None)] * 3, dtype="M8[us]")

        res, _ = array_strptime(arr, fmt=fmt, utc=False, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

        fmt = "%Y-%m-%d %H:%M:%S.%f"
        dtstr = dt.strftime(fmt)
        arr = np.array([dtstr] * 3, dtype=object)
        expected = np.array([dt.replace(tzinfo=None)] * 3, dtype="M8[us]")

        res, _ = array_strptime(arr, fmt=fmt, utc=False, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

        fmt = "ISO8601"
        res, _ = array_strptime(arr, fmt=fmt, utc=False, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

    @pytest.mark.parametrize("tz", [None, UTC])
    def test_array_strptime_resolution_mixed(self, tz):
        dt = datetime(2016, 1, 2, 3, 4, 5, 678900, tzinfo=tz)

        ts = pd.Timestamp(dt).as_unit("ns")

        arr = np.array([dt, ts], dtype=object)
        expected = np.array(
            [pd.Timestamp(dt).as_unit("ns").asm8, ts.asm8],
            dtype="M8[ns]",
        )

        fmt = "%Y-%m-%d %H:%M:%S"
        res, _ = array_strptime(arr, fmt=fmt, utc=False, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

        fmt = "ISO8601"
        res, _ = array_strptime(arr, fmt=fmt, utc=False, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

    def test_array_strptime_resolution_todaynow(self):
        # specifically case where today/now is the *first* item
        vals = np.array(["today", np.datetime64("2017-01-01", "us")], dtype=object)

        now = pd.Timestamp("now").asm8  # current-time-ok
        res, _ = array_strptime(vals, fmt="%Y-%m-%d", utc=False, creso=creso_infer)
        res2, _ = array_strptime(
            vals[::-1], fmt="%Y-%m-%d", utc=False, creso=creso_infer
        )

        # 1s is an arbitrary cutoff for call overhead; in local testing the
        #  actual difference is about 250us
        tolerance = np.timedelta64(1, "s")

        assert res.dtype == "M8[us]"
        assert abs(res[0] - now) < tolerance
        assert res[1] == vals[1]

        assert res2.dtype == "M8[us]"
        assert abs(res2[1] - now) < tolerance * 2
        assert res2[0] == vals[1]

    def test_array_strptime_str_outside_nano_range(self):
        vals = np.array(["2401-09-15"], dtype=object)
        expected = np.array(["2401-09-15"], dtype="M8[us]")
        fmt = "ISO8601"
        res, _ = array_strptime(vals, fmt=fmt, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

        # non-iso -> different path
        vals2 = np.array(["Sep 15, 2401"], dtype=object)
        expected2 = np.array(["2401-09-15"], dtype="M8[us]")
        fmt2 = "%b %d, %Y"
        res2, _ = array_strptime(vals2, fmt=fmt2, creso=creso_infer)
        tm.assert_numpy_array_equal(res2, expected2)

    @pytest.mark.parametrize(
        "val, fmt, expected",
        [
            ("31/12/2020", "%d/%m/%Y", "2020-12-31"),
            ("1/2/2020", "%d/%m/%Y", "2020-02-01"),
            ("29.02.2020 23:59:58", "%d.%m.%Y %H:%M:%S", "2020-02-29T23:59:58"),
            ("2020年3月4日", "%Y年%m月%d日", "2020-03-04"),
            ("01/02/68", "%m/%d/%y", "2068-01-02"),
            ("01/02/69", "%m/%d/%y", "1969-01-02"),
            ("1112", "%H1%M", "1900-01-01T11:02"),
            ("4:05", "%H:%M", "1900-01-01T04:05"),
            ("1/2/2020 .5", "%d/%m/%Y .%f", "2020-02-01T00:00:00.5"),
            ("1/2/2020 .123456789", "%d/%m/%Y .%f", "2020-02-01T00:00:00.123456789"),
            # accepted by the regular expression only
            ("13/2020", "%m%d/%Y", "2020-01-03"),
            ("1/2/2020   4", "%d/%m/%Y %H", "2020-02-01T04"),
            ("1/2/2020 T4", "%d/%m/%Y t%H", "2020-02-01T04"),
            ("1/2/2020 00:00:60", "%d/%m/%Y %H:%M:%S", "2020-02-01T00:01"),
        ],
    )
    def test_array_strptime_numeric_format(self, val, fmt, expected):
        vals = np.array([val], dtype=object)
        unit = "ns" if val.endswith("789") else "us"
        expected = np.array([expected], dtype=f"M8[{unit}]")
        res, _ = array_strptime(vals, fmt=fmt, creso=creso_infer)
        tm.assert_numpy_array_equal(res, expected)

    @pytest.mark.parametrize(
        "val, msg",
        [
            ("32/01/2020", "doesn't match format"),
            ("29/02/2021", "must be in range|out of range"),
            ("01/01/0000", "year"),
            ("01/01/20201", "unconverted data remains"),
            ("01/01/202", "doesn't match format"),
            ("01-01-2020", "doesn't match format"),
        ],
    )
    def test_array_strptime_numeric_format_invalid(self, val, msg):
        vals = np.array([val], dtype=object)
        with pytest.raises(ValueError, match=msg):
            array_strptime(vals, fmt="%d/%m/%Y", creso=creso_infer)

        res, _ = array_strptime(
            vals, fmt="%d/%m/%Y", errors="coerce", creso=creso_infer
        )
        assert np.isnat(res[0])
