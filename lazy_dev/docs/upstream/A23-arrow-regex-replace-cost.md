# A23: Arrow regex replace cost (ClickBench q29)

**Status:** recorded 2026-12-21, measured on pyarrow 26.0.1, first-pass
search for existing reports found none. **Nothing filed.** Any outward
action needs the human's go-ahead (see README guardrails).

**Substrate:** Arrow C++ compute, `replace_substring_regex` and
`extract_regex` (RE2).
**Surfaced by:** ClickBench q29, which takes the host out of every referer:
`replace(Referer, '^https?://(?:www\.)?([^/]+)/.*$', '\1')`, then groups by
it. Lazy pandas runs the replace through Arrow (four threads, ~430 ms of a
~650 ms query at 2M rows); Polars runs the whole query in ~200 ms.

## Measurements

1,847,038 non-empty referers from the ClickBench `hits` sample, one thread
each (`pa.set_cpu_count(1)`, `POLARS_MAX_THREADS=1`), best of 3:

| operation | ns / row |
|---|---:|
| Arrow `match_substring_regex` | 150 |
| Arrow `extract_regex` (same pattern, named group) | 876 |
| Arrow `replace_substring_regex` | 910 |
| Arrow `replace_substring_regex`, `max_replacements=1` | 1,595 |
| Polars `str.contains` (Rust `regex`) | 157 |
| Polars `str.extract` | 795 |
| Polars `str.replace` (first match only, its default) | 260 |

On 300,000 rows, other patterns:

| pattern | all replacements | `max_replacements=1` |
|---|---:|---:|
| `^https?://(?:www\.)?([^/]+)/.*$` | 799 | 1,479 |
| `^https?://(?:www\.)?([^/]+)/` | 349 | 608 |
| `([^/]+)` | 1,556 | 443 |

## What it shows

1. Matching is as fast in RE2 as in Rust's `regex`; reporting a capture
   costs about six times the match in both libraries (`extract`).
   So "RE2 is slow at captures" is not, by itself, the gap.
2. Polars' `replace` is 3.5 times faster than Arrow's on the same pattern,
   and 3 times faster than Polars' own `extract`. Its replace takes a
   cheaper path than its extract does; Arrow's replace costs what an
   extract costs.
3. **Candidate report:** for an anchored pattern, which can match at most
   once, `max_replacements=1` gives the same result as the default and is
   1.8 times SLOWER. Asking for less work should not cost more. For an
   unanchored pattern with many matches it is faster, as expected.
   The cause in `scalar_string_*.cc` (the regex replacer) is not read yet.
4. The `.*$` tail doubles the cost: the capture engine walks the rest of
   every URL to confirm the end anchor.

## Possible actions (none taken)

- Report item 3 as a performance issue with the table above, after reading
  the replacer source on Arrow `main` (`main`-first gate, README section 2.2).
- Look at how Polars / Rust `regex` replace avoids the capture cost (it may
  run the capture engine only over the matched span) and whether Arrow's
  replacer can do the same with RE2.
- In lazy pandas: nothing planned. Running the replace on the distinct
  values only gains about 10% (most referers are distinct).
