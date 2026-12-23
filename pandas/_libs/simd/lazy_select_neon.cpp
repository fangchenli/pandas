/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// NEON is part of every AArch64 CPU, so this needs no flag of its own and
// no check at run time.

#define LAZY_SELECT_ARCH xsimd::neon64
#define LAZY_SELECT_NAME(fn) pandas_lazy_neon_##fn
#include "lazy_select_arch.h"
#include "pandas/simd/lazy_utf8.hpp"

// (Only here and in the NEON / baseline builds: xsimd's AVX-512F has no byte
// compare, so the AVX-512 level uses this one.)
int pandas_lazy_neon_utf8_char_lengths(const int64_t *offsets,
                                       const uint8_t *data, size_t size,
                                       size_t start, size_t stop,
                                       int64_t *out) {
  return lazy_utf8::char_lengths(offsets, data, size, start, stop, out,
                                 lazy_utf8::continuation_mask<xsimd::neon64>);
}
