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

#if defined(PANDAS_LAZY_SELECT_X86)
#include "xsimd/xsimd.hpp" // IWYU pragma: keep
#endif
#include "pandas/simd/lazy_utf8.hpp"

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

#if defined(PANDAS_LAZY_SELECT_X86) || defined(PANDAS_LAZY_SELECT_NEON)
#include "lazy_select_impl.h"

// Levels: 2 is AVX-512F, 1 is AVX2 or NEON, 0 is neither. LAZY_SELECT_PICK
// calls a kernel of the current level (never 0: callers ask first), and
// LAZY_SELECT_LISTED one that tests listed rows, where a level has it.
#ifdef PANDAS_LAZY_SELECT_X86
#include "xsimd/xsimd.hpp" // IWYU pragma: keep

#define LAZY_SELECT_PICK(fn, ...)                                              \
  (level == 2 ? pandas_lazy_avx512_##fn(__VA_ARGS__)                           \
              : pandas_lazy_avx2_##fn(__VA_ARGS__))
#define LAZY_SELECT_LISTED(fn, ...)                                            \
  if (level == 2) {                                                            \
    return pandas_lazy_avx512_##fn(__VA_ARGS__);                               \
  }

namespace {
int detect() {
  const auto cpu = xsimd::available_architectures();
  return cpu.avx512f ? 2 : cpu.avx2 ? 1 : 0;
}
} // namespace
#else
// every AArch64 CPU has NEON
#define LAZY_SELECT_PICK(fn, ...) pandas_lazy_neon_##fn(__VA_ARGS__)
#define LAZY_SELECT_LISTED(fn, ...)

namespace {
int detect() { return 1; }
} // namespace
#endif

namespace {

int level = detect();

// The portable loop, for the one kernel AVX2 and NEON do not speed up: a
// gather there is no faster than loading the listed rows one by one.
template <class T, class Keep>
size_t listed_rows(const T *vals, const intptr_t *sel, size_t n, intptr_t *out,
                   Keep keep) {
  size_t k = 0;
  for (size_t i = 0; i < n; i++) {
    const intptr_t row = sel[i];
    const bool kept = keep(vals[row]);
    out[k] = row;
    k += kept;
  }
  return k;
}

} // namespace

int pandas_lazy_select_simd(void) { return level; }

int pandas_lazy_select_compares(void) {
#ifdef PANDAS_LAZY_SELECT_X86
  return level != 0;
#else
  // a loop over single rows is faster on the cores that have NEON
  return 0;
#endif
}

int pandas_lazy_select_limit(int most) {
  const int found = detect();
  level = most < found ? (most < 0 ? 0 : most) : found;
  return level;
}

size_t pandas_lazy_range_rows_i64(const int64_t *vals, size_t start, size_t end,
                                  int64_t lo, int64_t hi, intptr_t *out) {
  return LAZY_SELECT_PICK(range_rows_i64, vals, start, end, lo, hi, nullptr,
                          nullptr, out);
}

size_t pandas_lazy_range_rows_f64(const double *vals, size_t start, size_t end,
                                  double lo, double hi, int lo_strict,
                                  int hi_strict, intptr_t *out) {
  return LAZY_SELECT_PICK(range_rows_f64, vals, start, end, lo, hi, lo_strict,
                          hi_strict, nullptr, nullptr, out);
}

size_t pandas_lazy_range_code_rows_i64(const int64_t *vals, size_t start,
                                       size_t end, int64_t lo, int64_t hi,
                                       const uint8_t *codes,
                                       const uint8_t *table, intptr_t *out) {
  return LAZY_SELECT_PICK(range_rows_i64, vals, start, end, lo, hi, codes,
                          table, out);
}

size_t pandas_lazy_range_code_rows_f64(const double *vals, size_t start,
                                       size_t end, double lo, double hi,
                                       int lo_strict, int hi_strict,
                                       const uint8_t *codes,
                                       const uint8_t *table, intptr_t *out) {
  return LAZY_SELECT_PICK(range_rows_f64, vals, start, end, lo, hi, lo_strict,
                          hi_strict, codes, table, out);
}

size_t pandas_lazy_listed_rows_i64(const int64_t *vals, const intptr_t *sel,
                                   size_t n, int64_t lo, int64_t hi,
                                   intptr_t *out) {
  LAZY_SELECT_LISTED(listed_rows_i64, vals, sel, n, lo, hi, out)
  return listed_rows(vals, sel, n, out,
                     [=](int64_t v) { return v >= lo && v <= hi; });
}

size_t pandas_lazy_listed_rows_f64(const double *vals, const intptr_t *sel,
                                   size_t n, double lo, double hi,
                                   int lo_strict, int hi_strict,
                                   intptr_t *out) {
  LAZY_SELECT_LISTED(listed_rows_f64, vals, sel, n, lo, hi, lo_strict,
                     hi_strict, out)
  // comparisons with NaN are false, so NaN is never kept
  return listed_rows(vals, sel, n, out, [=](double v) {
    return (lo_strict ? v > lo : v >= lo) && (hi_strict ? v < hi : v <= hi);
  });
}

size_t pandas_lazy_compare_rows_i64(const int64_t *a, const int64_t *b,
                                    size_t start, size_t end, int op, int nat,
                                    intptr_t *out, size_t room) {
  return LAZY_SELECT_PICK(compare_rows_i64, a, b, start, end, op, nat, out,
                          room);
}

int pandas_lazy_utf8_char_lengths(const int64_t *offsets, const uint8_t *data,
                                  size_t size, size_t start, size_t stop,
                                  int64_t *out) {
#ifdef PANDAS_LAZY_SELECT_X86
  if (level != 0) {
    // AVX-512 too: xsimd's AVX-512F has no byte compare
    return pandas_lazy_avx2_utf8_char_lengths(offsets, data, size, start, stop,
                                              out);
  }
  // the baseline, SSE2: sixteen bytes a step
  return lazy_utf8::char_lengths(
      offsets, data, size, start, stop, out,
      lazy_utf8::continuation_mask<xsimd::default_arch>);
#else
  return pandas_lazy_neon_utf8_char_lengths(offsets, data, size, start, stop,
                                            out);
#endif
}

#else

// No vector implementation in this build: callers ask first and never get
// here.

int pandas_lazy_select_simd(void) { return 0; }

int pandas_lazy_select_compares(void) { return 0; }

int pandas_lazy_select_limit(int) { return 0; }

size_t pandas_lazy_range_rows_i64(const int64_t *, size_t, size_t, int64_t,
                                  int64_t, intptr_t *) {
  return 0;
}

size_t pandas_lazy_range_rows_f64(const double *, size_t, size_t, double,
                                  double, int, int, intptr_t *) {
  return 0;
}

size_t pandas_lazy_range_code_rows_i64(const int64_t *, size_t, size_t, int64_t,
                                       int64_t, const uint8_t *,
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

int pandas_lazy_utf8_char_lengths(const int64_t *offsets, const uint8_t *data,
                                  size_t size, size_t start, size_t stop,
                                  int64_t *out) {
  return lazy_utf8::char_lengths(offsets, data, size, start, stop, out,
                                 lazy_utf8::continuation_mask_bytes);
}

#endif
