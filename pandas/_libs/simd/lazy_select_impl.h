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

#define LAZY_SELECT_DECLARE(NAME)                                              \
  size_t NAME(range_rows_i64)(const int64_t *vals, size_t start, size_t end,   \
                              int64_t lo, int64_t hi, const uint8_t *codes,    \
                              const uint8_t *table, intptr_t *out);            \
  size_t NAME(range_rows_f64)(const double *vals, size_t start, size_t end,    \
                              double lo, double hi, int lo_strict,             \
                              int hi_strict, const uint8_t *codes,             \
                              const uint8_t *table, intptr_t *out);            \
  size_t NAME(listed_rows_i64)(const int64_t *vals, const intptr_t *sel,       \
                               size_t n, int64_t lo, int64_t hi,               \
                               intptr_t *out);                                 \
  size_t NAME(listed_rows_f64)(const double *vals, const intptr_t *sel,        \
                               size_t n, double lo, double hi, int lo_strict,  \
                               int hi_strict, intptr_t *out);                  \
  size_t NAME(compare_rows_i64)(const int64_t *a, const int64_t *b,            \
                                size_t start, size_t end, int op, int nat,     \
                                intptr_t *out, size_t room);

#define LAZY_SELECT_AVX512(fn) pandas_lazy_avx512_##fn
#define LAZY_SELECT_AVX2(fn) pandas_lazy_avx2_##fn
LAZY_SELECT_DECLARE(LAZY_SELECT_AVX512)
LAZY_SELECT_DECLARE(LAZY_SELECT_AVX2)
#define LAZY_SELECT_NEON(fn) pandas_lazy_neon_##fn
LAZY_SELECT_DECLARE(LAZY_SELECT_NEON)

void pandas_lazy_avx2_utf8_char_lengths(const int64_t *offsets,
                                        const uint8_t *data, size_t size,
                                        size_t start, size_t stop,
                                        int64_t *out);
void pandas_lazy_neon_utf8_char_lengths(const int64_t *offsets,
                                        const uint8_t *data, size_t size,
                                        size_t start, size_t stop,
                                        int64_t *out);

#ifdef __cplusplus
}
#endif
