/*
 * Swiss Table Hash Map Implementation for pandas
 *
 * Based on Google's Abseil Swiss Tables design:
 * https://abseil.io/about/design/swisstables
 *
 * Algorithm: open addressing. A probe compares the 16 control bytes at the
 * home slot at once, then the next group, then groups a fixed step apart that
 * depends on the key (swiss_far_step).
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

#include <Python.h>  // for PyTraceMalloc_Track
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>  // for malloc, calloc, free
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

// Memory is reported to tracemalloc in the domain that khash uses (see
// khash_python.h), so that the tables of both show up alike.
#define SWISSTABLE_TRACE_DOMAIN 424242

static inline void *swiss_traced(void *ptr, size_t size) {
    if (ptr != NULL) {
        PyTraceMalloc_Track(SWISSTABLE_TRACE_DOMAIN, (uintptr_t)ptr, size);
    }
    return ptr;
}

static inline void swiss_traced_free(void *ptr) {
    if (ptr != NULL) {
        PyTraceMalloc_Untrack(SWISSTABLE_TRACE_DOMAIN, (uintptr_t)ptr);
    }
    free(ptr);
}

#define SWISSTABLE_MALLOC(size) swiss_traced(malloc(size), size)

// Arrays of num elements: NULL if their size does not fit in size_t, which
// 32-bit platforms can reach
static inline void *swiss_malloc_array(size_t num, size_t size, size_t extra) {
    if (num > (SIZE_MAX - extra) / size) return NULL;
    return SWISSTABLE_MALLOC(num * size + extra);
}

static inline void *swiss_calloc_array(size_t num, size_t size) {
    if (num > SIZE_MAX / size) return NULL;
    return swiss_traced(calloc(num, size), num * size);
}
#define SWISSTABLE_FREE(ptr) swiss_traced_free(ptr)

static inline void swiss_free_array(void *ptr) { SWISSTABLE_FREE(ptr); }

// Make two arrays, of elements of key_size bytes and of int64_t, large enough
// for needed elements, keeping what they hold. Returns false if out of memory,
// leaving them as they were.
static inline bool swiss_value_count_room(void **keys, int64_t **counts,
                                          size_t key_size, size_t *room,
                                          size_t needed) {
    if (needed <= *room) return true;
    size_t grown = *room > SIZE_MAX / 2 ? SIZE_MAX : 2 * *room;
    if (grown < needed) grown = needed;
    void *new_keys = swiss_malloc_array(grown, key_size, 0);
    int64_t *new_counts = (int64_t *)swiss_malloc_array(grown, sizeof(int64_t), 0);
    if (!new_keys || !new_counts) {
        SWISSTABLE_FREE(new_keys);
        SWISSTABLE_FREE(new_counts);
        return false;
    }
    if (*room != 0) {
        memcpy(new_keys, *keys, *room * key_size);
        memcpy(new_counts, *counts, *room * sizeof(int64_t));
    }
    SWISSTABLE_FREE(*keys);
    SWISSTABLE_FREE(*counts);
    *keys = new_keys;
    *counts = new_counts;
    *room = grown;
    return true;
}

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

// Normalize capacity to power of 2, minimum 16. SIZE_MAX if there is no such
// power of 2: no allocation of that capacity succeeds, see swiss_malloc_array.
static inline size_t normalize_capacity(size_t n) {
    if (n < 16) return 16;
    if (n > SIZE_MAX / 2 + 1) return SIZE_MAX;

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
    // 16 / 13 of n, rounded up, without products that may not fit in size_t
    if (n == 0) return 0;
    if (n > SIZE_MAX / 2) return SIZE_MAX;
    return normalize_capacity(n + n / 13 * 3 + (n % 13 * 3 + 12) / 13);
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

// Capacity of a table of n keys for so many lookups that sparse keys pay off,
// see contains_sparse, or 0 if they do not. At most 1/4 full, if possible 1/8.
static inline size_t swiss_sparse_capacity(size_t n, size_t lookups) {
    size_t limit = lookups < SWISS_CACHED_CAPACITY ? lookups : SWISS_CACHED_CAPACITY;
    size_t capacity = swiss_capacity_for(n);
    if (capacity > limit / 4) return 0;
    return capacity * (capacity > limit / 8 ? 4 : 8);
}

// Largest part of a table that is used at first if there may be many
// duplicates, and the number of keys it is used for. Half full: the first keys
// of mostly distinct data then rarely collide.
#define SWISS_START_CAPACITY ((size_t)1 << 16)
#define SWISS_START_GROWTH (SWISS_START_CAPACITY / 2)
// Without values a table of twice the slots takes about the same memory. The
// keys are still looked at after SWISS_START_GROWTH of them, as moving them
// costs, and up to 100,000 values then never move.
#define SWISS_START_CAPACITY_KEYS (2 * SWISS_START_CAPACITY)

// Capacity that a table made with a hint of n values starts with
static inline size_t swiss_start_capacity(size_t n) {
    size_t capacity = swiss_capacity_hint(n);
    return capacity < SWISS_START_CAPACITY ? capacity : SWISS_START_CAPACITY;
}

// Whether a table with size keys can take more before it spreads out, as it is
// at most 5/8 full when all n values are in. New values get rarer, if anything,
// so the rest has at most as many as at the rate so far.
static inline bool swiss_has_room(size_t capacity, size_t size, size_t seen, size_t n) {
    double rest = n > seen ? (double)(n - seen) : 0.0;
    double distinct = (double)size + rest * (double)size / (double)seen;
    return size < capacity / 2 && distinct <= (double)(capacity / 8 * 5);
}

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

// Capacity to rehash to when no slot is left
static inline size_t swiss_grown_capacity(size_t capacity) {
    if (capacity > SIZE_MAX / 2) return SIZE_MAX;
    return capacity == 0 ? 16 : capacity * 2;
}

#endif  // PANDAS_SWISSTABLE_CORE_H
