/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// The per-architecture entry points behind pandas/lazy_select.h.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t pandas_lazy_avx512_range_rows_i64(const int64_t *vals, size_t start,
                                         size_t end, int64_t lo, int64_t hi,
                                         const uint8_t *codes,
                                         const uint8_t *table, intptr_t *out);
size_t pandas_lazy_avx512_range_rows_f64(const double *vals, size_t start,
                                         size_t end, double lo, double hi,
                                         int lo_strict, int hi_strict,
                                         const uint8_t *codes,
                                         const uint8_t *table, intptr_t *out);
size_t pandas_lazy_avx512_listed_rows_i64(const int64_t *vals,
                                          const intptr_t *sel, size_t n,
                                          int64_t lo, int64_t hi,
                                          intptr_t *out);
size_t pandas_lazy_avx512_listed_rows_f64(const double *vals,
                                          const intptr_t *sel, size_t n,
                                          double lo, double hi, int lo_strict,
                                          int hi_strict, intptr_t *out);
size_t pandas_lazy_avx512_compare_rows_i64(const int64_t *a, const int64_t *b,
                                           size_t start, size_t end, int op,
                                           int nat, intptr_t *out, size_t room);

#ifdef __cplusplus
}
#endif
