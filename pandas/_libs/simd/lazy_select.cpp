/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// Run-time choice of the selection kernels. Compiled for the baseline
// architecture: nothing here may need more than every supported CPU has.

#include "pandas/lazy_select.h"

#include <algorithm>

void pandas_lazy_sort_key_pos(int64_t *pairs, size_t n) {
  struct KeyPos {
    int64_t key;
    int64_t pos;
  };
  KeyPos *first = reinterpret_cast<KeyPos *>(pairs);
  std::sort(first, first + n, [](const KeyPos &a, const KeyPos &b) {
    return a.key < b.key || (a.key == b.key && a.pos < b.pos);
  });
}

#ifdef PANDAS_LAZY_SELECT_AVX512
#include "lazy_select_impl.h"
#include "xsimd/xsimd.hpp" // IWYU pragma: keep

int pandas_lazy_select_simd(void) {
  static const int available = xsimd::available_architectures().avx512f;
  return available;
}

size_t pandas_lazy_range_rows_i64(const int64_t *vals, size_t start, size_t end,
                                  int64_t lo, int64_t hi, intptr_t *out) {
  return pandas_lazy_avx512_range_rows_i64(vals, start, end, lo, hi, nullptr,
                                           nullptr, out);
}

size_t pandas_lazy_range_rows_f64(const double *vals, size_t start, size_t end,
                                  double lo, double hi, int lo_strict,
                                  int hi_strict, intptr_t *out) {
  return pandas_lazy_avx512_range_rows_f64(vals, start, end, lo, hi, lo_strict,
                                           hi_strict, nullptr, nullptr, out);
}

size_t pandas_lazy_range_code_rows_i64(const int64_t *vals, size_t start,
                                       size_t end, int64_t lo, int64_t hi,
                                       const uint8_t *codes,
                                       const uint8_t *table, intptr_t *out) {
  return pandas_lazy_avx512_range_rows_i64(vals, start, end, lo, hi, codes,
                                           table, out);
}

size_t pandas_lazy_range_code_rows_f64(const double *vals, size_t start,
                                       size_t end, double lo, double hi,
                                       int lo_strict, int hi_strict,
                                       const uint8_t *codes,
                                       const uint8_t *table, intptr_t *out) {
  return pandas_lazy_avx512_range_rows_f64(vals, start, end, lo, hi, lo_strict,
                                           hi_strict, codes, table, out);
}

size_t pandas_lazy_listed_rows_i64(const int64_t *vals, const intptr_t *sel,
                                   size_t n, int64_t lo, int64_t hi,
                                   intptr_t *out) {
  return pandas_lazy_avx512_listed_rows_i64(vals, sel, n, lo, hi, out);
}

size_t pandas_lazy_listed_rows_f64(const double *vals, const intptr_t *sel,
                                   size_t n, double lo, double hi,
                                   int lo_strict, int hi_strict,
                                   intptr_t *out) {
  return pandas_lazy_avx512_listed_rows_f64(vals, sel, n, lo, hi, lo_strict,
                                            hi_strict, out);
}

size_t pandas_lazy_compare_rows_i64(const int64_t *a, const int64_t *b,
                                    size_t start, size_t end, int op, int nat,
                                    intptr_t *out, size_t room) {
  return pandas_lazy_avx512_compare_rows_i64(a, b, start, end, op, nat, out,
                                             room);
}

#else

// No vector implementation in this build: callers ask first and never get
// here.

int pandas_lazy_select_simd(void) { return 0; }

size_t pandas_lazy_range_rows_i64(const int64_t *, size_t, size_t, int64_t,
                                  int64_t, intptr_t *) {
  return 0;
}

size_t pandas_lazy_range_rows_f64(const double *, size_t, size_t, double,
                                  double, int, int, intptr_t *) {
  return 0;
}

size_t pandas_lazy_range_code_rows_i64(const int64_t *, size_t, size_t,
                                       int64_t, int64_t, const uint8_t *,
                                       const uint8_t *, intptr_t *) {
  return 0;
}

size_t pandas_lazy_range_code_rows_f64(const double *, size_t, size_t, double,
                                       double, int, int, const uint8_t *,
                                       const uint8_t *, intptr_t *) {
  return 0;
}

size_t pandas_lazy_listed_rows_i64(const int64_t *, const intptr_t *, size_t,
                                   int64_t, int64_t, intptr_t *) {
  return 0;
}

size_t pandas_lazy_listed_rows_f64(const double *, const intptr_t *, size_t,
                                   double, double, int, int, intptr_t *) {
  return 0;
}

size_t pandas_lazy_compare_rows_i64(const int64_t *, const int64_t *, size_t,
                                    size_t, int, int, intptr_t *, size_t) {
  return 0;
}

#endif
