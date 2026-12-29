/*
 * Swiss Table Hash Map Implementation for pandas
 *
 * Based on Google's Abseil Swiss Tables design:
 * https://abseil.io/about/design/swisstables
 *
 * Algorithm: Open addressing with SIMD-accelerated quadratic probing
 *
 * Key features:
 * - Control bytes store 7-bit hash fragments (h2)
 * - SIMD compares 16 control bytes in parallel (SSE2 on x86, NEON on ARM,
 *   through xsimd, so this needs a C++ compiler)
 * - Load factor: 81.25% (vs khash's 77%)
 * - Cache-efficient metadata scanning
 *
 * License: BSD-3-Clause (pandas)
 */

#ifndef PANDAS_SWISSTABLE_CORE_H
#define PANDAS_SWISSTABLE_CORE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>  // for malloc, free (used by SWISSTABLE_MALLOC/FREE defaults)
#include <string.h>  // for memcpy, memset
#include <assert.h>  // for assert in countr_zero

// MSVC intrinsics for _BitScanForward
#if defined(_MSC_VER)
#include <intrin.h>
#endif

// SSE2 or NEON through xsimd, like pandas/simd; other CPUs compare in a loop
#include "pandas_simd_config.h"
#if defined(PANDAS_HAVE_SSE2) || defined(PANDAS_HAVE_NEON)
    #define SWISSTABLE_SIMD
    #include "xsimd/xsimd.hpp"
#endif

// Control byte values
#define CTRL_EMPTY   ((int8_t)0x80)  // -128: Empty slot
#define CTRL_DELETED ((int8_t)0xFE)  // -2: Deleted slot (tombstone)
// 0x00-0x7F: Occupied slot, stores swiss_h2(hash)

// Number of control bytes that are compared at once
#define GROUP_WIDTH ((size_t)16)

// The slot to look at first is given by the top bits of the hash, as those of
// a product depend on all bits of the key. The lowest 3 bits choose between 8
// neighbours: these are the only bits in which the hashes of 8 neighbouring
// integers differ, so that they share a cache line, see swiss_fibonacci.
// shift is 64 - log2(capacity).
static inline size_t swiss_home_slot(uint64_t hash, int shift) {
    return (size_t)(hash >> shift) ^ (size_t)(hash & 7);
}

// Slots to move by when the first two groups are full. Uses other bits than
// the home slot, as keys with a common factor can share those: multiples of a
// large Fibonacci number do. An odd number of groups reaches all of them.
static inline size_t swiss_far_step(uint64_t hash) {
    return (size_t)(((hash >> 3) ^ (hash >> 30)) | 1) * GROUP_WIDTH;
}

// 7 bits of the hash that are stored to compare keys with, 0x00-0x7F
// The lowest bits must take part to tell neighbouring keys apart.
static inline int8_t swiss_h2(uint64_t hash) {
    return (int8_t)(((hash >> 20) ^ hash) & 0x7F);
}

// Memory allocation macros (default to malloc/free; can be overridden by pandas).
#ifndef SWISSTABLE_MALLOC
#define SWISSTABLE_MALLOC(size) malloc(size)
#endif

#ifndef SWISSTABLE_FREE
#define SWISSTABLE_FREE(ptr) free(ptr)
#endif

// Group: GROUP_WIDTH control bytes, compared at once
#ifdef SWISSTABLE_SIMD
    #ifdef PANDAS_HAVE_SSE2
typedef xsimd::batch<int8_t, xsimd::sse2> Group;
    #else
typedef xsimd::batch<int8_t, xsimd::neon64> Group;
    #endif
static_assert(Group::size == GROUP_WIDTH, "one control byte per lane");
#else
typedef struct {
    int8_t ctrl[GROUP_WIDTH];
} Group;
#endif

static inline Group group_load(const int8_t *ctrl) {
#ifdef SWISSTABLE_SIMD
    return Group::load_unaligned(ctrl);
#else
    Group g;
    memcpy(g.ctrl, ctrl, GROUP_WIDTH);
    return g;
#endif
}

// Match control bytes against h2, returns bitmask
static inline uint16_t group_match(Group g, int8_t h2) {
#ifdef SWISSTABLE_SIMD
    return (uint16_t)(g == Group(h2)).mask();
#else
    uint16_t mask = 0;
    for (size_t i = 0; i < GROUP_WIDTH; i++) {
        mask |= (uint16_t)((g.ctrl[i] == h2) << i);
    }
    return mask;
#endif
}

// Check if control byte indicates occupied slot
static inline bool is_full(int8_t ctrl) {
    return ctrl >= 0;  // 0x00-0x7F
}

// Count trailing zeros (position of first set bit)
// Precondition: x must be non-zero (calling with x == 0 is undefined behavior)
static inline int countr_zero(uint16_t x) {
    assert(x != 0);  // Verify precondition
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long index;
    _BitScanForward(&index, x);
    return (int)index;
#else
    int count = 0;
    while ((x & 1) == 0 && count < 16) {
        x >>= 1;
        count++;
    }
    return count;
#endif
}

// Normalize capacity to power of 2, minimum 16
static inline size_t normalize_capacity(size_t n) {
    if (n < 16) return 16;

    // Round up to next power of 2
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
#if SIZE_MAX > UINT32_MAX
    n |= n >> 32;
#endif
    n++;

    return n;
}

// Calculate growth_left from capacity (81.25% load factor)
static inline size_t capacity_to_growth(size_t capacity) {
    if (capacity == 0) return 0;
    // 13/16 = 81.25% load factor
    // Multiply first to preserve precision (though capacity is always power-of-2)
    return capacity * 13 / 16;
}

// Smallest capacity that holds n elements without growing
static inline size_t swiss_capacity_for(size_t n) {
    return n == 0 ? 0 : normalize_capacity((n * 16 + 12) / 13);
}

// Starting capacity for a table that is offered n values, many of which may
// be duplicates. Capped like khash's SIZE_HINT_LIMIT: a table far larger than
// the number of distinct values is slow to allocate and to touch.
static inline size_t swiss_capacity_hint(size_t n) {
    const size_t limit = (size_t)1 << 21;
    size_t capacity = n < limit ? swiss_capacity_for(n) : limit;
    return capacity < limit ? capacity : limit;
}

// Tables up to this capacity count as small, see single_slot_first: with 8-byte
// keys, about what fits in the second level cache
#define SWISS_CACHED_CAPACITY ((size_t)1 << 17)

// Largest part of a table that is used at first if there may be many
// duplicates, and the number of keys it is used for. Half full: the first keys
// of mostly distinct data then rarely collide.
#define SWISS_START_CAPACITY ((size_t)1 << 16)
#define SWISS_START_GROWTH (SWISS_START_CAPACITY / 2)

// Capacity to spread out to, after a part of n values had size distinct ones.
// The fewer duplicates so far, the more distinct values there must be. For
// values drawn at random from d distinct ones, seen of them have
// d * (1 - exp(-seen / d)) distinct ones; this solves the first terms for d.
static inline size_t swiss_estimated_capacity(size_t size, size_t seen, size_t n) {
    double duplicates = seen > size ? 1.0 - (double)size / (double)seen : 0.0;
    double seen_per_distinct = 2.0 * duplicates * (1.0 + 2.0 / 3.0 * duplicates);
    double distinct = (double)n;
    if (seen_per_distinct * distinct > (double)seen) {
        distinct = (double)seen / seen_per_distinct;
    }
    // Aim for at most half full, so an estimate that is too low still fits
    return normalize_capacity((size_t)(2.0 * distinct));
}

// Capacity to rehash to when no slot is left: the same one if tombstones
// used up at least half of the slots, else double
static inline size_t swiss_grown_capacity(size_t capacity, size_t size) {
    if (capacity == 0) return 16;
    return size < capacity_to_growth(capacity) / 2 ? capacity : capacity * 2;
}

#endif  // PANDAS_SWISSTABLE_CORE_H
