"""Typical pandas scripts, captured: which of the queries they run export, and why not."""

import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "capture"))
warnings.simplefilter("ignore")
import typical_scripts as T
from exporter import CannotExport, to_sql
from pandas.lazy.capture import Capture, rows
from pandas.lazy.capture.base import unwrap

data = T.make_data(20000)
scripts = {
    k: f
    for k, f in vars(T).items()
    if callable(f)
    and getattr(f, "__code__", None)
    and f.__code__.co_varnames[:2] == ("pd", "t")
}
ran = []
real = rows.run


def spy(query, *, of=None):
    ran.append(query)
    return real(query, of=of)


rows.run = spy
why, whole, total, right = Counter(), 0, 0, 0
for name, f in scripts.items():
    ran.clear()
    s = Capture()
    tables = {k: s.frame(d) for k, d in data.items()}
    try:
        unwrap(f(s.pandas, tables))
    except Exception as e:
        print(name, "raises", str(e)[:80])
        continue
    states = []
    for q in ran:
        try:
            to_sql(q, data)
            states.append("ok")
        except CannotExport as e:
            states.append(str(e).split("(extra")[0].split("(row labels")[0])
        except Exception as e:
            states.append(f"ERROR {type(e).__name__} {str(e)[:60]}")
    falls = s.fallbacks
    total += len(ran)
    right += states.count("ok")
    whole += set(states) == {"ok"} and not falls
    why.update(x for x in states if x != "ok")
    print(
        f"{name:16} {len(ran)} queries, {len(falls)} eager steps: {dict(Counter(states))}"
    )
print(
    len(scripts),
    "scripts,",
    whole,
    "export in full;",
    right,
    "of",
    total,
    "queries export (text made, not run)",
)
for k, v in why.most_common():
    print(v, k)
