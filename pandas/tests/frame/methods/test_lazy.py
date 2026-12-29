import pytest

import pandas.util._test_decorators as td

from pandas import DataFrame
import pandas._testing as tm


def test_lazy():
    pytest.importorskip("pyarrow")
    df = DataFrame({"a": [1, 2]})
    result = df.lazy().collect()
    tm.assert_frame_equal(result, df)


@td.skip_if_installed("pyarrow")
def test_lazy_needs_pyarrow():
    with pytest.raises(ImportError, match="pyarrow"):
        DataFrame({"a": [1, 2]}).lazy()
