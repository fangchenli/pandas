/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// Lengths in characters of UTF-8 strings. Included by the baseline
// translation unit and by the AVX2 and NEON ones, each compiled with its own
// flags; everything here has internal linkage so that no function compiled
// with those flags can be picked by the linker for code that runs on older
// CPUs.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
namespace lazy_utf8 {

/// Set bits of `x`: the POPCNT instruction where this translation unit may
/// use it, else a bit trick (the x86-64 baseline lacks it).
inline std::int64_t bit_count(std::uint64_t x) {
#if defined(__POPCNT__) || defined(__aarch64__)
  return __builtin_popcountll(x);
#else
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
  return static_cast<std::int64_t>((x * 0x0101010101010101ULL) >> 56);
#endif
}

/// Bit `j` set where byte `j` of `p[0:64]` is a UTF-8 continuation byte
/// (`10xxxxxx`), a byte at a time.
inline std::uint64_t continuation_mask_bytes(const std::uint8_t *p) {
  std::uint64_t mask = 0;
  for (std::size_t j = 0; j < 64; j++) {
    mask |= static_cast<std::uint64_t>((p[j] & 0xC0) == 0x80) << j;
  }
  return mask;
}

#ifdef XSIMD_HPP
/// The same a vector at a time: as a signed byte, a continuation byte is
/// below -64.
template <class Arch>
inline std::uint64_t continuation_mask(const std::uint8_t *p) {
  using signed_batch = xsimd::batch<std::int8_t, Arch>;
  constexpr std::size_t step = signed_batch::size;
  static_assert(64 % step == 0, "a block must be whole vectors");
  const signed_batch least(static_cast<std::int8_t>(-64));
  std::uint64_t mask = 0;
  for (std::size_t j = 0; j < 64; j += step) {
    const auto v = signed_batch::load_unaligned(
        reinterpret_cast<const std::int8_t *>(p + j));
    mask |= static_cast<std::uint64_t>((v < least).mask()) << j;
  }
  return mask;
}
#endif

/// For rows `start:stop` of a valid UTF-8 string column (`offsets` into
/// `data` of `size` bytes), write the length in characters to `out[row]`:
/// the row's bytes less its continuation bytes. `mask(p)` gives the
/// continuation bytes of the 64 bytes at `p` as bits.
///
/// The rows' bytes are read as one run of 64-byte blocks (aligned in the
/// buffer), not row by row: a stretch of blocks at a time, each block's
/// mask is kept with the count of continuation bytes before it; then those
/// before a row's end are its block's count plus the mask's bits below the
/// end, with no loop over the row's bytes. False (and the rows after
/// left unwritten) where the offsets step down.
template <class Mask>
bool char_lengths(const std::int64_t *offsets, const std::uint8_t *data,
                  std::size_t size, std::size_t start, std::size_t stop,
                  std::int64_t *out, Mask mask) {
  if (stop <= start) {
    return true;
  }
  constexpr std::int64_t stretch = 1024;
  std::uint64_t masks[stretch];
  std::int64_t before[stretch];
  const std::int64_t first = offsets[start];
  const std::int64_t last = offsets[stop];
  const std::int64_t room = static_cast<std::int64_t>(size);
  std::int64_t seen = 0;   // continuation bytes from `first` to the block
  std::int64_t at_end = 0; // those before the previous row's end
  std::size_t row = start;
  for (std::int64_t from = first & ~std::int64_t{63}; from < last;
       from += 64 * stretch) {
    const std::int64_t blocks = std::min(stretch, (last - from + 63) / 64);
    for (std::int64_t b = 0; b < blocks; b++) {
      const std::int64_t q = from + 64 * b;
      std::uint64_t bits;
      if (q + 64 <= room) {
        bits = mask(data + q);
      } else {
        // the end of the buffer: its last bytes, padded
        std::uint8_t block[64] = {0};
        std::memcpy(block, data + q, static_cast<std::size_t>(room - q));
        bits = mask(block);
      }
      if (q < first) {
        bits &= ~std::uint64_t{0} << (first - q);
      }
      masks[b] = bits;
      before[b] = seen;
      seen += bit_count(bits);
    }
    const std::int64_t reach = from + 64 * blocks;
    for (; row < stop && offsets[row + 1] < reach; row++) {
      const std::int64_t end = offsets[row + 1];
      if (end < offsets[row]) {
        return false; // (its block would lie before the stretch)
      }
      const std::int64_t b = (end - from) >> 6;
      const std::int64_t count =
          before[b] +
          bit_count(masks[b] & ((std::uint64_t{1} << (end & 63)) - 1));
      out[row] = (end - offsets[row]) - (count - at_end);
      at_end = count;
    }
  }
  // rows that end where the last block does (or empty rows at `first`)
  for (; row < stop; row++) {
    if (offsets[row + 1] < offsets[row]) {
      return false;
    }
    out[row] = (offsets[row + 1] - offsets[row]) - (seen - at_end);
    at_end = seen;
  }
  return true;
}

} // namespace lazy_utf8
} // namespace
