"""
Texts written from their codes (``backends/arrow/coded_text.py``), and the text columns
of few values that a Parquet scan reads that way (``_read_few_texts``).
"""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pandas._libs.lazy_string import (
    size_of_codes,
    texts_of_codes,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import scan
from pandas.lazy.backends.arrow import coded_text
from pandas.lazy.backends.arrow.coded_text import texts_of
from pandas.lazy.physical.scan import (
    parquet as scans,
    tasks,
)

TEXTS = ["", "a", "é" * 5, "x" * 15, "y" * 16, "z" * 17, "w" * 64, "v" * 65, "u" * 300]


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(coded_text, "_ROWS", 300)
    monkeypatch.setattr(scans, "_PLACED_MIN_ROWS", 1)
    monkeypatch.setattr(tasks, "_PLACED_ROWS", 700)


def chunk(rng, n, texts=TEXTS, missing=0.0, kind=pa.large_string()):
    codes = pa.array(rng.integers(0, len(texts), n), mask=rng.random(n) < missing)
    return pa.DictionaryArray.from_arrays(codes, pa.array(texts, kind))


def same(chunks):
    result = texts_of(chunks)
    result.validate(full=True)
    expected = [c.dictionary.cast(pa.large_string()).take(c.indices) for c in chunks]
    assert result.equals(pa.concat_arrays(expected))


@pytest.mark.parametrize("copied", [True, False])
@pytest.mark.parametrize("missing", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_texts(monkeypatch, copied, missing, kind):
    # (with the dictionary copied, with room after its last text, or as it is)
    if not copied:
        monkeypatch.setattr(coded_text, "_SMALL_DICTIONARY", 0)
    rng = np.random.default_rng(0)
    same([chunk(rng, 2_000, missing=missing, kind=kind)])
    same([chunk(rng, 2_000, texts, kind=kind) for texts in (TEXTS, ["b", "c"], [""])])
    # (only some of the chunks with missing values)
    same([chunk(rng, 700), chunk(rng, 11, missing=missing), chunk(rng, 700)])


def test_missing_in_the_dictionary():
    rng = np.random.default_rng(1)
    same([chunk(rng, 1_000, ["a", None, "bc"], missing=0.1), chunk(rng, 500)])


def test_slices():
    rng = np.random.default_rng(2)
    whole = chunk(rng, 1_000, missing=0.3)
    same([whole.slice(13, 501), whole.slice(990)])
    texts = pa.array(TEXTS, pa.large_string()).slice(2, 5)
    codes = pa.array(rng.integers(0, 5, 400))
    same([pa.DictionaryArray.from_arrays(codes, texts)])


def test_empty():
    empty = chunk(np.random.default_rng(3), 0)
    assert texts_of([]).equals(pa.array([], pa.large_string()))
    assert texts_of([empty]).equals(pa.array([], pa.large_string()))
    none = pa.array([None, None], pa.int32())
    nothing = pa.DictionaryArray.from_arrays(none, pa.array([], pa.large_string()))
    assert texts_of([nothing]).to_pylist() == [None, None]


def test_kernels_check_their_input():
    offsets = np.array([0, 1, 3], dtype=np.int64)
    data = np.frombuffer(b"abb", dtype=np.uint8)
    all_there = np.empty(0, dtype=np.uint8)
    good = np.array([0, 1], dtype=np.int32)
    for bad in (np.array([0, 2], dtype=np.int32), np.array([-1, 0], dtype=np.int32)):
        with pytest.raises(IndexError, match="no text"):
            size_of_codes(offsets, bad, all_there)
    rows, out = np.empty(2, dtype=np.int64), np.empty(3, dtype=np.uint8)
    texts_of_codes(offsets, data, good, all_there, rows, out, 0, 3)
    assert out.tobytes() == b"abb" and rows.tolist() == [0, 1]
    for codes, start, stop in [
        (np.array([0, 2], dtype=np.int32), 0, 3),
        (good, 0, 2),
        (good[::-1].copy(), 1, 3),
        (good[:1].repeat(2), 0, 3),
    ]:
        with pytest.raises(ValueError, match="do not fill"):
            texts_of_codes(offsets, data, codes, all_there, rows, out, start, stop)
    with pytest.raises(ValueError, match="no room"):
        texts_of_codes(offsets, data, good, all_there, rows, out, 1, 4)


@pytest.fixture
def placed(monkeypatch):
    """The columns read by ``_read_few_texts``, a set a scan."""
    found = []
    read = scans.PhysicalParquetScan._read_few_texts

    def recorded(self, dataset):
        out = read(self, dataset)
        found.append(set(out))
        return out

    monkeypatch.setattr(scans.PhysicalParquetScan, "_read_few_texts", recorded)
    return found


@pytest.fixture
def table():
    rng = np.random.default_rng(4)
    n = 5_000
    few = [TEXTS[i % 5] for i in rng.integers(0, 5, n)]
    return pa.table(
        {
            "few": few,
            "gaps": pa.array(few, mask=rng.random(n) < 0.3),
            "large": pa.array(few, pa.large_string()),
            "many": [f"{i}{'x' * 20}" for i in rng.permutation(n)],
            "number": np.arange(n),
            "category": pa.array(few).dictionary_encode(),
        }
    )


@pytest.mark.parametrize("row_group_size", [130, 1_000, 5_000])
def test_scan(table, tmp_path, placed, row_group_size):
    path = tmp_path / "t.parquet"
    pq.write_table(table, path, row_group_size=row_group_size)
    result = scan(path).collect()
    tm.assert_frame_equal(result, pd.read_parquet(path))
    assert placed[0] == {"few", "gaps", "large"}
    result = scan(path).select("number", "gaps").collect()
    tm.assert_frame_equal(result, pd.read_parquet(path)[["number", "gaps"]])


@pytest.mark.parametrize(
    "names", [["few", "number", "gaps"], ["many", "few", "number"], ["gaps", "few"]]
)
def test_order_of_columns(table, tmp_path, names):
    path = tmp_path / "t.parquet"
    pq.write_table(table, path)
    result = scan(path).select(*names).collect()
    tm.assert_frame_equal(result, pd.read_parquet(path)[names])


def test_files(table, tmp_path, placed):
    # the second file has its texts without a dictionary, the third none at all
    pq.write_table(table, tmp_path / "a.parquet", row_group_size=900)
    pq.write_table(table, tmp_path / "b.parquet", use_dictionary=["gaps"])
    files = str(tmp_path / "*.parquet")
    result = scan(files).select("few", "gaps").collect()
    expected = pd.read_parquet(tmp_path / "a.parquet", columns=["few", "gaps"])
    tm.assert_frame_equal(result, pd.concat([expected, expected], ignore_index=True))
    assert placed[0] == {"gaps"}
    pq.write_table(table.slice(0, 0), tmp_path / "c.parquet")
    result = scan(files).select("few", "gaps").collect()
    tm.assert_frame_equal(result, pd.concat([expected, expected], ignore_index=True))


def test_dictionary_given_up(tmp_path):
    # a writer that stops coding within a row group
    rng = np.random.default_rng(5)
    texts = [f"t{i}" for i in rng.integers(0, 3, 3_000)]
    texts += [f"{i:09}" for i in range(2_000)]
    path = tmp_path / "t.parquet"
    pq.write_table(
        pa.table({"text": texts}),
        path,
        dictionary_pagesize_limit=500,
        data_page_size=99,
    )
    tm.assert_frame_equal(scan(path).collect(), pd.DataFrame({"text": texts}))
