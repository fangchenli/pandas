/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// The selection kernels for one architecture. Included by one source file
// per architecture, compiled with that architecture enabled, after it
// defines LAZY_SELECT_ARCH (the xsimd architecture) and LAZY_SELECT_NAME
// (the entry points' names, see lazy_select_impl.h).

#include "lazy_select_impl.h"
#include "pandas/simd/lazy_select_simd.hpp"

size_t LAZY_SELECT_NAME(range_rows_i64)(const int64_t *vals, size_t start,
                                        size_t end, int64_t lo, int64_t hi,
                                        const uint8_t *codes,
                                        const uint8_t *table, intptr_t *out) {
  return lazy_select::range_rows_i64<LAZY_SELECT_ARCH>(vals, start, end, lo, hi,
                                                       codes, table, out);
}

size_t LAZY_SELECT_NAME(range_rows_f64)(const double *vals, size_t start,
                                        size_t end, double lo, double hi,
                                        int lo_strict, int hi_strict,
                                        const uint8_t *codes,
                                        const uint8_t *table, intptr_t *out) {
  return lazy_select::range_rows_f64<LAZY_SELECT_ARCH>(
      vals, start, end, lo, hi, lo_strict != 0, hi_strict != 0, codes, table,
      out);
}

size_t LAZY_SELECT_NAME(listed_rows_i64)(const int64_t *vals,
                                         const intptr_t *sel, size_t n,
                                         int64_t lo, int64_t hi,
                                         intptr_t *out) {
  return lazy_select::range_rows_i64<LAZY_SELECT_ARCH>(
      vals, 0, n, lo, hi, nullptr, nullptr, out, sel);
}

size_t LAZY_SELECT_NAME(listed_rows_f64)(const double *vals,
                                         const intptr_t *sel, size_t n,
                                         double lo, double hi, int lo_strict,
                                         int hi_strict, intptr_t *out) {
  return lazy_select::range_rows_f64<LAZY_SELECT_ARCH>(
      vals, 0, n, lo, hi, lo_strict != 0, hi_strict != 0, nullptr, nullptr, out,
      sel);
}

size_t LAZY_SELECT_NAME(compare_rows_i64)(const int64_t *a, const int64_t *b,
                                          size_t start, size_t end, int op,
                                          int nat, intptr_t *out, size_t room) {
  return lazy_select::compare_rows_i64<LAZY_SELECT_ARCH>(a, b, start, end, op,
                                                         nat != 0, out, room);
}
