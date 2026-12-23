/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Selection kernels of the lazy engine with a vector implementation picked
/// at run time. `pandas_lazy_select_simd` says which one this CPU gets:
/// 2 for AVX-512F (a compare leaves a bit mask and one instruction packs the
/// kept row numbers), 1 for AVX2 (the same with a table of permutations) or
/// NEON (eight rows a step, their offsets from a table), 0 for none; with 0 the
/// other functions must not be called and the callers keep their portable
/// loops.
int pandas_lazy_select_simd(void);

/// Use at most this level from now on (for tests and A/B runs; a level the
/// CPU does not have is never used). Returns the level in use.
int pandas_lazy_select_limit(int most);

/// Rows `i` in `start:end` with `lo <= vals[i] <= hi`, written in order to
/// the start of `out` (room for `end - start`). Returns their count.
size_t pandas_lazy_range_rows_i64(const int64_t *vals, size_t start, size_t end,
                                  int64_t lo, int64_t hi, intptr_t *out);

/// The same for doubles; a strict bound excludes its value. NaN is not kept.
size_t pandas_lazy_range_rows_f64(const double *vals, size_t start, size_t end,
                                  double lo, double hi, int lo_strict,
                                  int hi_strict, intptr_t *out);

/// The range tests above restricted to rows whose one-byte code `table`
/// (256 entries, nonzero keeps) keeps.
size_t pandas_lazy_range_code_rows_i64(const int64_t *vals, size_t start,
                                       size_t end, int64_t lo, int64_t hi,
                                       const uint8_t *codes,
                                       const uint8_t *table, intptr_t *out);
size_t pandas_lazy_range_code_rows_f64(const double *vals, size_t start,
                                       size_t end, double lo, double hi,
                                       int lo_strict, int hi_strict,
                                       const uint8_t *codes,
                                       const uint8_t *table, intptr_t *out);

/// The range tests over the `n` rows listed in `sel` (each inside the
/// column) instead of a range of rows. `out` has room for `n` and may be
/// `sel` itself.
size_t pandas_lazy_listed_rows_i64(const int64_t *vals, const intptr_t *sel,
                                   size_t n, int64_t lo, int64_t hi,
                                   intptr_t *out);
size_t pandas_lazy_listed_rows_f64(const double *vals, const intptr_t *sel,
                                   size_t n, double lo, double hi,
                                   int lo_strict, int hi_strict, intptr_t *out);

/// Rows `i` in `start:end` with `a[i] <op> b[i]` (`op`: 0 `<`, 1 `<=`,
/// 2 `>`, 3 `>=`, 4 `==`, 5 `!=`); with `nat` the smallest int64 is NaT.
/// `out` null: only counts. Otherwise writes exactly the kept rows to `out`
/// (nothing beyond them, so threads can fill adjacent ranges) and stops
/// with SIZE_MAX if there are more than `room`.
size_t pandas_lazy_compare_rows_i64(const int64_t *a, const int64_t *b,
                                    size_t start, size_t end, int op, int nat,
                                    intptr_t *out, size_t room);

/// Is the kernel above faster than a loop at the level in use? (Not on
/// NEON, where it must not be called.)
int pandas_lazy_select_compares(void);

/// Sort `n` (key, position) pairs, laid out one after the other in
/// `pairs`, by key and then by position.
void pandas_lazy_sort_key_pos(int64_t *pairs, size_t n);

/// For rows `start:stop` of a valid UTF-8 string column (`offsets` into
/// `data` of `size` bytes), write the length in characters (code points)
/// to `out[row]`: the row's bytes less its continuation bytes. Any build
/// and level (AVX2 or NEON where the level has them, else the baseline).
/// 0 where the offsets step down (rows after that are left unwritten).
int pandas_lazy_utf8_char_lengths(const int64_t *offsets, const uint8_t *data,
                                  size_t size, size_t start, size_t stop,
                                  int64_t *out);

#ifdef __cplusplus
}
#endif
