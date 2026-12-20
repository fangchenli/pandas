/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// Compiled for the baseline architecture (SSE2 / NEON), like the moments
// kernels: the search is bound by how fast the strings arrive from memory,
// and sixteen bytes per step already keep up with that.

#include "pandas/lazy_strfind.h"

#ifdef PANDAS_LAZY_STRFIND_SIMD
#include "xsimd/xsimd.hpp" // IWYU pragma: keep
#include <cstring>

namespace {

using byte_batch = xsimd::batch<std::uint8_t>;

inline int lowest_bit(std::uint64_t bits) {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long index;
  _BitScanForward64(&index, bits);
  return static_cast<int>(index);
#else
  return __builtin_ctzll(bits);
#endif
}

/// First occurrence of `needle` (`m >= 1` bytes) in `h[0:n]`, or null.
const std::uint8_t *find_plain(const std::uint8_t *h, std::ptrdiff_t n,
                               const std::uint8_t *needle, std::ptrdiff_t m) {
  if (n < m) {
    return nullptr;
  }
  const std::uint8_t *end = h + n - m + 1;
  while (h < end) {
    const auto *p = static_cast<const std::uint8_t *>(
        std::memchr(h, needle[0], static_cast<std::size_t>(end - h)));
    if (p == nullptr) {
      return nullptr;
    }
    if (std::memcmp(p, needle, static_cast<std::size_t>(m)) == 0) {
      return p;
    }
    h = p + 1;
  }
  return nullptr;
}

/// The same, a vector at a time: positions whose byte equals the needle's
/// first and whose byte `m - 1` further equals its last are candidates
/// (few in text), and only those are compared in full.
const std::uint8_t *find_vector(const std::uint8_t *h, std::ptrdiff_t n,
                                const std::uint8_t *needle, std::ptrdiff_t m) {
  constexpr std::ptrdiff_t step = byte_batch::size;
  const byte_batch first(needle[0]);
  const byte_batch last(needle[m - 1]);
  std::ptrdiff_t i = 0;
  for (; i + m - 1 + step <= n; i += step) {
    const auto head = byte_batch::load_unaligned(h + i);
    const auto tail = byte_batch::load_unaligned(h + i + m - 1);
    std::uint64_t bits = ((head == first) & (tail == last)).mask();
    while (bits != 0) {
      const std::uint8_t *p = h + i + lowest_bit(bits);
      if (std::memcmp(p, needle, static_cast<std::size_t>(m)) == 0) {
        return p;
      }
      bits &= bits - 1;
    }
  }
  return find_plain(h + i, n - i, needle, m);
}

} // namespace

int pandas_lazy_strfind_simd(void) { return 1; }

void pandas_lazy_literal_chain_match(const int64_t *offsets,
                                     const uint8_t *data,
                                     const uint8_t *const *literals,
                                     const int64_t *lengths, size_t k,
                                     size_t start, size_t stop, uint8_t *out,
                                     int dotted) {
  if (stop <= start) {
    return;
  }
  std::memset(out + start, 0, stop - start);
  const std::uint8_t *pos = data + offsets[start];
  const std::uint8_t *const end = data + offsets[stop];
  const std::ptrdiff_t m = static_cast<std::ptrdiff_t>(lengths[0]);
  std::size_t row = start;
  while (pos < end) {
    const std::uint8_t *hit = find_vector(pos, end - pos, literals[0], m);
    if (hit == nullptr) {
      return;
    }
    // the row the hit starts in (its bytes end after `hit`)
    const std::int64_t at = hit - data;
    while (offsets[row + 1] <= at) {
      row++;
    }
    const std::uint8_t *const row_end = data + offsets[row + 1];
    if (hit + m > row_end) {
      // runs into the next row: no match here; the row has no later one
      pos = row_end;
      continue;
    }
    // the first occurrence in this row: place the other literals after it
    const std::uint8_t *cursor = hit + m;
    std::uint8_t status = 1;
    for (std::size_t j = 1; j < k; j++) {
      const std::ptrdiff_t mj = static_cast<std::ptrdiff_t>(lengths[j]);
      const std::uint8_t *next =
          find_plain(cursor, row_end - cursor, literals[j], mj);
      if (next == nullptr) {
        status = 0;
        break;
      }
      cursor = next + mj;
    }
    if (status == 1 && dotted != 0 &&
        std::memchr(hit, '\n', static_cast<std::size_t>(cursor - hit)) !=
            nullptr) {
      status = 2;
    }
    out[row] = status;
    pos = row_end;
  }
}

#else

int pandas_lazy_strfind_simd(void) { return 0; }

void pandas_lazy_literal_chain_match(const int64_t *, const uint8_t *,
                                     const uint8_t *const *, const int64_t *,
                                     size_t, size_t, size_t, uint8_t *, int) {}

#endif
