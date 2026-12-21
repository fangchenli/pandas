# A23: Arrow regex replace cost (ClickBench q29)

> **STATUS (2026-12-21): still reproduces on pyarrow 27.0.0.** Synthetic 300,000 URLs, one thread, pattern `^https?://(?:www\.)?([^/]+)/.*$`: default 729 ns a row, `max_replacements=1` 1,456 ns a row, same result. Second search of apache/arrow (`replace_substring_regex performance`, `... max_replacements slow`) found nothing. Nothing filed.

**Status:** recorded 2026-12-21, measured on pyarrow 26.0.1, first-pass
search for existing reports found none, cause found and worked around in
lazy pandas the same day. **Nothing filed.** Any outward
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

## Why Polars' replace is cheaper (read 2026-12-21, polars-runtime 2.2.0)

`crates/polars-ops/src/chunked_array/strings/namespace.rs`, `MatchesToEnd`:
for `str.replace` (one replacement) of a pattern that parses (with
`regex_syntax`) as `<head> .* $` at the top level, with a replacement that
does not read the whole match (`$0`), Polars compiles the head alone. In a
string without a newline, `.*$` matches whatever follows, so the whole
match runs from the head's match to the end of the string and has the
head's groups; only the head's groups are looked for (`head.captures(s)`).
When the match starts at 0 and the replacement is one group (`${1}`), the
group is returned as it is, without building a string. Rows holding a
newline take the ordinary path. The `.*$` tail is what made captures
expensive (item 4 above): the capture engine walks the rest of every URL.

So the gap is not RE2 against Rust `regex`: it is one rewrite of the
pattern that Arrow does not do.

## What lazy pandas does now

`pandas/lazy/backends/arrow/regex_tail.py` makes the same split with Arrow
kernels for `^<head>.*$` (head anchored at the start, groups by number
only, no flags; Python's parser checks the shape): `extract_regex` of the
head with its groups named, the replacement filled in from the groups with
`binary_join_element_wise`, unmatched rows unchanged, rows with a newline
through `replace_substring_regex`. One thread, 1.85M referers: 826 to 318
ns a row. ClickBench q29 (four threads, 2M rows): about 650 to 410 ms in
memory, 750 to 590 ms from Parquet.

## Possible actions (none taken)

- Arrow: the same split inside `replace_substring_regex` (RE2 can report
  the head's groups with `RE2::Match` over the head pattern, anchored at
  the start). That would give every Arrow user the gain. Read the replacer
  on Arrow `main` first (`main`-first gate, README section 2.2).
- Arrow: report item 3 (`max_replacements=1` slower than the default for
  an anchored pattern) with the table above.
