/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// Selection kernels written against xsimd for an architecture with
// `xsimd::compress` (AVX-512F). Included by exactly one translation unit
// per architecture, compiled with that architecture's flags; everything
// here has internal linkage so that no function compiled with those flags
// can be picked by the linker for code that runs on older CPUs.

#pragma once

#include "xsimd/xsimd.hpp" // IWYU pragma: keep
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
namespace lazy_select {

template <class Arch> using rows_batch = xsimd::batch<std::int64_t, Arch>;

inline int popcount(std::uint64_t bits) {
#if defined(_MSC_VER) && !defined(__clang__)
  return static_cast<int>(__popcnt64(bits));
#else
  return __builtin_popcountll(bits);
#endif
}

template <class Arch> rows_batch<Arch> first_rows(std::size_t start) {
  std::array<std::int64_t, rows_batch<Arch>::size> init{};
  for (std::size_t j = 0; j < init.size(); j++) {
    init[j] = static_cast<std::int64_t>(start + j);
  }
  return rows_batch<Arch>::load_unaligned(init.data());
}

/// The rows of `rows` whose bit is set in `bits`, packed to the front and
/// stored at `dst` (a full vector is written, whatever the count).
template <class Arch>
inline void store_kept(rows_batch<Arch> rows, std::uint64_t bits,
                       std::int64_t *dst) {
  // one instruction on AVX-512F
  xsimd::compress(rows, xsimd::batch_bool<std::int64_t, Arch>::from_mask(bits))
      .store_unaligned(dst);
}

#if XSIMD_WITH_AVX2
// AVX2 has no compress. xsimd's generic one (a swizzle through a mask
// computed per call) is slower than a plain loop here, and so is its
// run-time swizzle of 64-bit lanes; a table of the sixteen permutations,
// as pairs of 32-bit lanes, and one permute is as fast as AVX-512 on a
// range scan.
alignas(32) constexpr std::uint32_t kept_lanes[16][8] = {
    {0, 1, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 0, 1},
    {2, 3, 0, 1, 0, 1, 0, 1}, {0, 1, 2, 3, 0, 1, 0, 1},
    {4, 5, 0, 1, 0, 1, 0, 1}, {0, 1, 4, 5, 0, 1, 0, 1},
    {2, 3, 4, 5, 0, 1, 0, 1}, {0, 1, 2, 3, 4, 5, 0, 1},
    {6, 7, 0, 1, 0, 1, 0, 1}, {0, 1, 6, 7, 0, 1, 0, 1},
    {2, 3, 6, 7, 0, 1, 0, 1}, {0, 1, 2, 3, 6, 7, 0, 1},
    {4, 5, 6, 7, 0, 1, 0, 1}, {0, 1, 4, 5, 6, 7, 0, 1},
    {2, 3, 4, 5, 6, 7, 0, 1}, {0, 1, 2, 3, 4, 5, 6, 7},
};

template <>
inline void store_kept<xsimd::avx2>(rows_batch<xsimd::avx2> rows,
                                    std::uint64_t bits, std::int64_t *dst) {
  const __m256i lanes =
      _mm256_load_si256(reinterpret_cast<const __m256i *>(kept_lanes[bits]));
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst),
                      _mm256_permutevar8x32_epi32(rows, lanes));
}
#endif

/// One bit per row of a vector: does `table` keep its code?
template <std::size_t N>
inline std::uint64_t code_bits(const std::uint8_t *codes,
                               const std::uint8_t *table) {
  std::uint64_t bits = 0;
  for (std::size_t j = 0; j < N; j++) {
    bits |= static_cast<std::uint64_t>(table[codes[j]] != 0) << j;
  }
  return bits;
}

/// Rows of `start:end` that `keep` keeps, packed into `out` (room for
/// `end - start`: a full vector is stored at the write position, which
/// never runs ahead of the read position). `keep` tests a vector or a
/// single value; `codes` may be null.
template <class Arch, class T, class Keep>
std::size_t select_rows(const T *vals, std::size_t start, std::size_t end,
                        const std::uint8_t *codes, const std::uint8_t *table,
                        std::intptr_t *out, Keep keep) {
  using value_batch = xsimd::batch<T, Arch>;
  using row_bool = xsimd::batch_bool<std::int64_t, Arch>;
  constexpr std::size_t step = value_batch::size;
  static_assert(step == rows_batch<Arch>::size);
  static_assert(sizeof(std::intptr_t) == sizeof(std::int64_t));

  auto *dst = reinterpret_cast<std::int64_t *>(out);
  std::size_t k = 0;
  std::size_t i = start;
  auto rows = first_rows<Arch>(start);
  const rows_batch<Arch> advance(static_cast<std::int64_t>(step));
  for (; i + step <= end; i += step) {
    std::uint64_t bits = keep(value_batch::load_unaligned(vals + i)).mask();
    if (codes != nullptr) {
      bits &= code_bits<step>(codes + i, table);
    }
    store_kept<Arch>(rows, bits, dst + k);
    k += static_cast<std::size_t>(popcount(bits));
    rows += advance;
  }
  for (; i < end; i++) {
    bool kept = keep(vals[i]);
    if (codes != nullptr) {
      kept = kept && table[codes[i]] != 0;
    }
    dst[k] = static_cast<std::int64_t>(i);
    k += kept;
  }
  return k;
}

/// `select_rows` over the rows listed in `sel` (`n` of them) instead of a
/// range: their values are gathered. `out` may be `sel` itself.
template <class Arch, class T, class Keep>
std::size_t select_listed_rows(const T *vals, const std::intptr_t *sel,
                               std::size_t n, std::intptr_t *out, Keep keep) {
  using value_batch = xsimd::batch<T, Arch>;
  using row_bool = xsimd::batch_bool<std::int64_t, Arch>;
  constexpr std::size_t step = value_batch::size;
  static_assert(step == rows_batch<Arch>::size);
  static_assert(sizeof(std::intptr_t) == sizeof(std::int64_t));

  const auto *src = reinterpret_cast<const std::int64_t *>(sel);
  auto *dst = reinterpret_cast<std::int64_t *>(out);
  std::size_t k = 0;
  std::size_t i = 0;
  for (; i + step <= n; i += step) {
    const auto rows = rows_batch<Arch>::load_unaligned(src + i);
    const std::uint64_t bits = keep(value_batch::gather(vals, rows)).mask();
    store_kept<Arch>(rows, bits, dst + k);
    k += static_cast<std::size_t>(popcount(bits));
  }
  for (; i < n; i++) {
    const std::int64_t row = src[i];
    const bool kept = keep(vals[row]);
    dst[k] = row;
    k += kept;
  }
  return k;
}

template <class Arch, class T, class Keep>
std::size_t select_either(const T *vals, const std::intptr_t *sel,
                          std::size_t start, std::size_t end,
                          const std::uint8_t *codes, const std::uint8_t *table,
                          std::intptr_t *out, Keep keep) {
  if (sel != nullptr) {
    return select_listed_rows<Arch, T>(vals, sel, end - start, out, keep);
  }
  return select_rows<Arch, T>(vals, start, end, codes, table, out, keep);
}

template <class Arch>
std::size_t
range_rows_f64(const double *vals, std::size_t start, std::size_t end,
               double lo, double hi, bool lo_strict, bool hi_strict,
               const std::uint8_t *codes, const std::uint8_t *table,
               std::intptr_t *out, const std::intptr_t *sel = nullptr) {
  // comparisons with NaN are false, so NaN is never kept
  if (lo_strict && hi_strict) {
    return select_either<Arch, double>(
        vals, sel, start, end, codes, table, out,
        [=](auto v) { return (v > decltype(v)(lo)) & (v < decltype(v)(hi)); });
  }
  if (lo_strict) {
    return select_either<Arch, double>(
        vals, sel, start, end, codes, table, out,
        [=](auto v) { return (v > decltype(v)(lo)) & (v <= decltype(v)(hi)); });
  }
  if (hi_strict) {
    return select_either<Arch, double>(
        vals, sel, start, end, codes, table, out,
        [=](auto v) { return (v >= decltype(v)(lo)) & (v < decltype(v)(hi)); });
  }
  return select_either<Arch, double>(
      vals, sel, start, end, codes, table, out,
      [=](auto v) { return (v >= decltype(v)(lo)) & (v <= decltype(v)(hi)); });
}

template <class Arch>
std::size_t range_rows_i64(const std::int64_t *vals, std::size_t start,
                           std::size_t end, std::int64_t lo, std::int64_t hi,
                           const std::uint8_t *codes, const std::uint8_t *table,
                           std::intptr_t *out,
                           const std::intptr_t *sel = nullptr) {
  return select_either<Arch, std::int64_t>(
      vals, sel, start, end, codes, table, out,
      [=](auto v) { return (v >= decltype(v)(lo)) & (v <= decltype(v)(hi)); });
}

template <class Arch, class V> inline auto compare_op(V a, V b, int op) {
  switch (op) {
  case 0:
    return a < b;
  case 1:
    return a <= b;
  case 2:
    return a > b;
  case 3:
    return a >= b;
  case 4:
    return a == b;
  default:
    return a != b;
  }
}

template <class Arch>
std::size_t compare_rows_i64(const std::int64_t *a, const std::int64_t *b,
                             std::size_t start, std::size_t end, int op,
                             bool nat, std::intptr_t *out, std::size_t room) {
  using batch = rows_batch<Arch>;
  using row_bool = xsimd::batch_bool<std::int64_t, Arch>;
  constexpr std::size_t step = batch::size;
  constexpr std::size_t chunk = 4096;
  static_assert(chunk % step == 0);
  constexpr std::int64_t NAT = std::numeric_limits<std::int64_t>::min();
  const std::uint64_t all = (std::uint64_t{1} << step) - 1;
  const batch vnat(NAT);
  const batch advance(static_cast<std::int64_t>(step));
  // kept rows of one chunk; a full vector is stored at each write position
  std::array<std::int64_t, chunk + step> local;

  std::size_t total = 0;
  for (std::size_t c = start; c < end; c += chunk) {
    const std::size_t stop = end - c > chunk ? c + chunk : end;
    std::size_t k = 0;
    std::size_t i = c;
    auto rows = first_rows<Arch>(c);
    for (; i + step <= stop; i += step) {
      const auto va = batch::load_unaligned(a + i);
      const auto vb = batch::load_unaligned(b + i);
      std::uint64_t bits = compare_op<Arch>(va, vb, op).mask();
      if (nat) {
        // NaT compares False to everything, and unequal to everything
        const std::uint64_t missing = ((va == vnat) | (vb == vnat)).mask();
        bits = op == 5 ? (bits | missing) : (bits & ~missing);
      }
      bits &= all;
      if (out != nullptr) {
        store_kept<Arch>(rows, bits, local.data() + k);
        rows += advance;
      }
      k += static_cast<std::size_t>(popcount(bits));
    }
    for (; i < stop; i++) {
      bool kept = compare_op<Arch>(a[i], b[i], op);
      if (nat) {
        const bool missing = a[i] == NAT || b[i] == NAT;
        kept = op == 5 ? (kept || missing) : (kept && !missing);
      }
      local[k] = static_cast<std::int64_t>(i);
      k += kept;
    }
    if (out != nullptr && k != 0) {
      if (total + k > room) {
        return SIZE_MAX;
      }
      std::memcpy(out + total, local.data(), k * sizeof(std::int64_t));
    }
    total += k;
  }
  return total;
}

} // namespace lazy_select
} // namespace
