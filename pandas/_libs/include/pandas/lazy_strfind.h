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

/// Does this build have the vector search below (it needs xsimd for the
/// baseline architecture)? If not, the function must not be called.
int pandas_lazy_strfind_simd(void);

/// For rows `start:stop` of a string column (`offsets` into `data`), write
/// to `out[row]` 1 where the `k` literals occur in order, 0 where they do
/// not, and 2 (`dotted` only) where the match found spans a newline. Every
/// literal has at least one byte.
///
/// The first literal is searched in the rows' bytes as one run, a vector
/// at a time, instead of row by row: most rows hold no candidate and are
/// passed over without being looked at as rows.
void pandas_lazy_literal_chain_match(const int64_t *offsets,
                                     const uint8_t *data,
                                     const uint8_t *const *literals,
                                     const int64_t *lengths, size_t k,
                                     size_t start, size_t stop, uint8_t *out,
                                     int dotted);

#ifdef __cplusplus
}
#endif
