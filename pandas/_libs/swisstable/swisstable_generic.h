/*
 * Type-Generic Swiss Table Implementation for pandas
 *
 * Usage:
 *   // Define a Swiss Table for int64_t keys -> size_t values:
 *   SWISSTABLE_INIT(int64, int64_t, size_t, hash_int64, key_equal_int64)
 *
 *   // This creates:
 *   //   - SwissTable_int64 (the struct type)
 *   //   - swiss_int64_init(), swiss_int64_destroy(), etc.
 *
 * Similar to khash's KHASH_INIT macro system.
 *
 * Memory layout: three separate arrays, like khash
 *   ctrl: capacity + 16 bytes, see swisstable_core.h
 *   keys: capacity
 *   vals: capacity
 *
 * One block for all three is slower: with 8-byte keys it passes malloc's
 * 32 MiB mmap threshold at 2^21 slots, so every table is made of fresh pages.
 */

#ifndef PANDAS_SWISSTABLE_GENERIC_H
#define PANDAS_SWISSTABLE_GENERIC_H

#include "swisstable_core.h"
#include <stdlib.h>

/* For functions called once per value, too large for compilers to inline */
#if defined(_MSC_VER)
  #define SWISS_ALWAYS_INLINE __forceinline
  #define SWISS_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define SWISS_ALWAYS_INLINE inline __attribute__((always_inline))
  #define SWISS_NOINLINE __attribute__((noinline))
#else
  #define SWISS_ALWAYS_INLINE inline
  #define SWISS_NOINLINE
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define SWISS_LIKELY(x) __builtin_expect(!!(x), 1)
#else
  #define SWISS_LIKELY(x) (x)
#endif

/*
 * SWISSTABLE_INIT - Generate a complete Swiss Table implementation
 *
 * Parameters:
 *   name      - Suffix for function/type names (e.g., "int64" -> SwissTable_int64)
 *   key_t     - Key type (e.g., int64_t)
 *   val_t     - Value type (e.g., size_t)
 *   hash_fn   - Hash function: uint64_t hash_fn(key_t key)
 *   equal_fn  - Equality function: bool equal_fn(key_t a, key_t b)
 */
#define SWISSTABLE_INIT(name, key_t, val_t, hash_fn, equal_fn) \
    SWISSTABLE_INIT_IMPL(name, key_t, val_t, hash_fn, equal_fn)

#define SWISSTABLE_INIT_IMPL(name, key_t, val_t, hash_fn, equal_fn) \
 \
/* Table structure */ \
typedef struct { \
    size_t capacity;     /* Number of slots: 0, or a power of 2 >= 16 */ \
    size_t mask;         /* capacity - 1 */ \
    int shift;           /* 64 - log2(capacity), see swiss_home_slot */ \
    size_t size;         /* Number of keys */ \
    size_t growth_left;  /* EMPTY slots that can be used before a rehash */ \
    size_t allocated;    /* Number of slots that the arrays have room for */ \
    int8_t *ctrl; \
    key_t *keys; \
    val_t *vals; \
    bool uses_vals;      /* If not, vals is NULL */ \
} SwissTable_##name; \
 \
static inline void swiss_##name##_destroy(SwissTable_##name *table) { \
    if (!table) return; \
    SWISSTABLE_FREE(table->ctrl); \
    SWISSTABLE_FREE(table->keys); \
    SWISSTABLE_FREE(table->vals); \
    SWISSTABLE_FREE(table); \
} \
 \
/* Empty the table and use the first capacity slots of its arrays */ \
static inline void swiss_##name##_reset(SwissTable_##name *table, size_t capacity) { \
    memset(table->ctrl, CTRL_EMPTY, capacity + GROUP_WIDTH); \
    table->capacity = capacity; \
    table->mask = capacity - 1; \
    table->size = 0; \
    table->growth_left = capacity_to_growth(capacity); \
    table->shift = 64; \
    for (; capacity > 1; capacity >>= 1) table->shift--; \
} \
 \
/* Create an empty table with a capacity of 0 or a power of 2 >= 16. */ \
/* Without uses_vals, only insert_key_only, contains and delete work. */ \
/* Returns NULL if out of memory. */ \
static inline SwissTable_##name* swiss_##name##_init_with_capacity( \
        size_t capacity, bool uses_vals) { \
    SwissTable_##name *table = (SwissTable_##name*)SWISSTABLE_MALLOC(sizeof(SwissTable_##name)); \
    if (!table) return NULL; \
    memset(table, 0, sizeof(*table)); \
    table->uses_vals = uses_vals; \
    if (capacity > 0) { \
        table->ctrl = (int8_t*)SWISSTABLE_MALLOC(capacity + GROUP_WIDTH); \
        table->keys = (key_t*)SWISSTABLE_MALLOC(capacity * sizeof(key_t)); \
        if (uses_vals) { \
            table->vals = (val_t*)SWISSTABLE_MALLOC(capacity * sizeof(val_t)); \
        } \
        if (!table->ctrl || !table->keys || (uses_vals && !table->vals)) { \
            swiss_##name##_destroy(table); \
            return NULL; \
        } \
        table->allocated = capacity; \
        swiss_##name##_reset(table, capacity); \
    } \
    return table; \
} \
 \
/* Create an empty table that is offered n keys, maybe with many duplicates. */ \
/* The arrays have room for n keys, but only a part is used until it is full: */ \
/* few distinct keys spread over a large table would miss the cache. */ \
/* Returns NULL if out of memory. */ \
static inline SwissTable_##name* swiss_##name##_init_with_hint(size_t n, bool uses_vals) { \
    SwissTable_##name *table = swiss_##name##_init_with_capacity( \
        swiss_capacity_hint(n), uses_vals); \
    if (table && table->capacity > SWISS_START_CAPACITY) { \
        swiss_##name##_reset(table, SWISS_START_CAPACITY); \
        table->growth_left = SWISS_START_GROWTH; \
    } \
    return table; \
} \
/* Remove all keys but keep the capacity */ \
static inline void swiss_##name##_clear(SwissTable_##name *table) { \
    if (table->capacity == 0) return; \
    swiss_##name##_reset(table, table->capacity); \
} \
 \
/* The first GROUP_WIDTH control bytes are mirrored at the end, so that a */ \
/* group can be loaded from any slot without wrapping around */ \
static inline void swiss_##name##_set_ctrl(SwissTable_##name *table, size_t slot, int8_t ctrl) { \
    table->ctrl[slot] = ctrl; \
    if (slot < GROUP_WIDTH) { \
        table->ctrl[table->capacity + slot] = ctrl; \
    } \
} \
 \
/* Find the slot of a key, or else the EMPTY slot to insert it in. */ \
/* Returns whether the key was found. The capacity must not be 0. */ \
static SWISS_ALWAYS_INLINE bool swiss_##name##_probe( \
        const SwissTable_##name *table, key_t key, uint64_t hash, size_t *slot, \
        bool single_slot_first) { \
    int8_t h2 = swiss_h2(hash); \
    size_t offset = swiss_home_slot(hash, table->shift); \
    /* In a table that is large or mostly empty, the first slot settles most */ \
    /* keys. The CPU guesses so and loads the key early. In a small, full */ \
    /* table the wrong guesses cost more than comparing a group at once. */ \
    if (single_slot_first) { \
        int8_t ctrl = table->ctrl[offset]; \
        if (ctrl == CTRL_EMPTY) { \
            *slot = offset; \
            return false; \
        } \
        if (ctrl == h2 && equal_fn(table->keys[offset], key)) { \
            *slot = offset; \
            return true; \
        } \
    } \
    /* First the next group, likely in the same cache line, then far away */ \
    for (size_t step = GROUP_WIDTH;; step = swiss_far_step(hash)) { \
        Group group = group_load(&table->ctrl[offset]); \
        uint32_t matches = group_match(group, h2); \
        while (matches != 0) { \
            size_t candidate = (offset + countr_zero(matches)) & table->mask; \
            if (equal_fn(table->keys[candidate], key)) { \
                *slot = candidate; \
                return true; \
            } \
            matches &= matches - 1; \
        } \
        /* An insert would have used this EMPTY slot, so the key is absent */ \
        uint32_t empty = group_match(group, CTRL_EMPTY); \
        if (empty != 0) { \
            *slot = (offset + countr_zero(empty)) & table->mask; \
            return false; \
        } \
        offset = (offset + step) & table->mask; \
    } \
} \
 \
/* Rehash to another capacity; drops the slots of deleted keys. */ \
/* Returns false if out of memory, leaving the table as it was. */ \
static SWISS_NOINLINE bool swiss_##name##_rehash(SwissTable_##name *table, size_t capacity) { \
    bool in_place = capacity <= table->allocated; \
    /* Either a copy of this table, or the arrays that it gets */ \
    SwissTable_##name *other = swiss_##name##_init_with_capacity( \
        in_place ? table->capacity : capacity, table->uses_vals); \
    if (!other) return false; \
    if (in_place) { \
        memcpy(other->ctrl, table->ctrl, table->capacity); \
        memcpy(other->keys, table->keys, table->capacity * sizeof(key_t)); \
        if (table->uses_vals) memcpy(other->vals, table->vals, table->capacity * sizeof(val_t)); \
        other->size = table->size; \
        swiss_##name##_reset(table, capacity); \
    } else { \
        SwissTable_##name grown = *other; \
        *other = *table; \
        *table = grown; \
    } \
    for (size_t i = 0; i < other->capacity; i++) { \
        if (is_full(other->ctrl[i])) { \
            uint64_t hash = hash_fn(other->keys[i]); \
            size_t slot = swiss_home_slot(hash, table->shift); \
            /* The keys are distinct, so any EMPTY slot of the probe will do */ \
            for (size_t step = GROUP_WIDTH;; step = swiss_far_step(hash)) { \
                uint32_t empty = group_match(group_load(&table->ctrl[slot]), CTRL_EMPTY); \
                if (empty != 0) { \
                    slot = (slot + countr_zero(empty)) & table->mask; \
                    break; \
                } \
                slot = (slot + step) & table->mask; \
            } \
            swiss_##name##_set_ctrl(table, slot, swiss_h2(hash)); \
            table->keys[slot] = other->keys[i]; \
            if (table->uses_vals) table->vals[slot] = other->vals[i]; \
        } \
    } \
    table->size = other->size; \
    table->growth_left -= other->size; \
    swiss_##name##_destroy(other); \
    return true; \
} \
/* Make room for more keys */ \
static SWISS_NOINLINE bool swiss_##name##_grow(SwissTable_##name *table) { \
    size_t capacity = swiss_grown_capacity(table->capacity, table->size); \
    return swiss_##name##_rehash( \
        table, capacity > table->allocated ? capacity : table->allocated); \
} \
 \
/* If only a part of the arrays is used and it is full, use as much as the */ \
/* keys seen so far suggest. To call after inserting one of n keys. Without */ \
/* it, the next insert uses all of the arrays. Returns false if out of memory. */ \
static inline bool swiss_##name##_spread_out( \
        SwissTable_##name *table, size_t seen, size_t n) { \
    if (table->growth_left != 0 || table->capacity >= table->allocated) return true; \
    size_t capacity = swiss_estimated_capacity(table->size, seen, n); \
    /* At least 4 times larger, so that there are few rehashes */ \
    if (capacity < 4 * table->capacity) capacity = 4 * table->capacity; \
    if (capacity > table->allocated) capacity = table->allocated; \
    return swiss_##name##_rehash(table, capacity); \
} \
 \
/* Find the slot of a key, inserting the key if it is absent. */ \
/* Returns 1 if inserted, 0 if the key was there, -1 if out of memory. */ \
/* The caller sets the value of an inserted key. */ \
static SWISS_ALWAYS_INLINE int swiss_##name##_find_or_insert( \
        SwissTable_##name *table, key_t key, size_t *slot) { \
    uint64_t hash = hash_fn(key); \
    if (table->capacity != 0 && swiss_##name##_probe(table, key, hash, slot, true)) { \
        return 0; \
    } \
    if (table->growth_left == 0) { \
        if (!swiss_##name##_grow(table)) return -1; \
        swiss_##name##_probe(table, key, hash, slot, true); \
    } \
    swiss_##name##_set_ctrl(table, *slot, swiss_h2(hash)); \
    table->keys[*slot] = key; \
    table->size++; \
    table->growth_left--; \
    return 1; \
} \
 \
/* Set the value of a key. Returns as find_or_insert. */ \
static inline int swiss_##name##_insert(SwissTable_##name *table, key_t key, val_t val) { \
    size_t slot = 0; \
    int ret = swiss_##name##_find_or_insert(table, key, &slot); \
    if (ret >= 0) table->vals[slot] = val; \
    return ret; \
} \
 \
/* Insert a key whose value is not used. Returns as find_or_insert. */ \
static SWISS_ALWAYS_INLINE int swiss_##name##_insert_key_only(SwissTable_##name *table, key_t key) { \
    size_t slot = 0; \
    return swiss_##name##_find_or_insert(table, key, &slot); \
} \
 \
/* Set the value of a key if it is absent, else write its value to *val_out. */ \
/* Returns as find_or_insert. */ \
static SWISS_ALWAYS_INLINE int swiss_##name##_insert_if_absent( \
        SwissTable_##name *table, key_t key, val_t new_val, val_t *val_out) { \
    size_t slot = 0; \
    int ret = swiss_##name##_find_or_insert(table, key, &slot); \
    if (ret == 1) { \
        table->vals[slot] = new_val; \
    } else if (ret == 0) { \
        *val_out = table->vals[slot]; \
    } \
    return ret; \
} \
 \
/* Add 1 to the value of a key, which starts at 0. Returns as find_or_insert. */ \
static SWISS_ALWAYS_INLINE int swiss_##name##_increment(SwissTable_##name *table, key_t key) { \
    size_t slot = 0; \
    int ret = swiss_##name##_find_or_insert(table, key, &slot); \
    if (ret >= 0) table->vals[slot] = ret ? 1 : table->vals[slot] + 1; \
    return ret; \
} \
 \
static SWISS_ALWAYS_INLINE bool swiss_##name##_contains(const SwissTable_##name *table, key_t key) { \
    size_t slot = 0; \
    return table->capacity != 0 && swiss_##name##_probe( \
        table, key, hash_fn(key), &slot, table->capacity > SWISS_CACHED_CAPACITY); \
} \
 \
/* Write the value of a key to *val_out. Returns whether it was found. */ \
static inline bool swiss_##name##_get(const SwissTable_##name *table, key_t key, val_t *val_out) { \
    size_t slot = 0; \
    if (table->capacity == 0 || !swiss_##name##_probe( \
        table, key, hash_fn(key), &slot, table->capacity > SWISS_CACHED_CAPACITY)) { \
        return false; \
    } \
    *val_out = table->vals[slot]; \
    return true; \
} \
 \
/* Remove a key. Returns whether it was found. */ \
static inline bool swiss_##name##_delete(SwissTable_##name *table, key_t key) { \
    size_t slot = 0; \
    if (table->capacity == 0 || !swiss_##name##_probe( \
        table, key, hash_fn(key), &slot, table->capacity > SWISS_CACHED_CAPACITY)) { \
        return false; \
    } \
    /* Not EMPTY, which would end the probes of other keys. The slot is not */ \
    /* given back to growth_left: only a rehash makes it usable again. */ \
    swiss_##name##_set_ctrl(table, slot, CTRL_DELETED); \
    table->size--; \
    return true; \
} \
 \
/* The first slot >= slot that has a key, or the capacity */ \
static inline size_t swiss_##name##_iter_next(const SwissTable_##name *table, size_t slot) { \
    while (slot < table->capacity && !is_full(table->ctrl[slot])) { \
        slot++; \
    } \
    return slot; \
} \
 \
static inline key_t swiss_##name##_key_at(const SwissTable_##name *table, size_t slot) { \
    return table->keys[slot]; \
} \
 \
static inline val_t swiss_##name##_val_at(const SwissTable_##name *table, size_t slot) { \
    return table->vals[slot]; \
}

/*
 * DIRECT_TABLE_INIT - The same functions for 8 and 16-bit integers
 *
 * There are so few possible keys that each has its own slot: no hash, no
 * probe, no growth. ukey_t is the unsigned type of the same size as key_t.
 */
#define DIRECT_TABLE_INIT(name, key_t, ukey_t, val_t) \
/* Table structure: a slot for every possible key, so keys are not stored */ \
typedef struct { \
    size_t capacity;  /* Number of possible keys */ \
    size_t size;      /* Number of keys */ \
    uint8_t *used; \
    val_t *vals;      /* NULL if only the keys are used */ \
} SwissTable_##name; \
 \
static inline void swiss_##name##_destroy(SwissTable_##name *table) { \
    if (!table) return; \
    SWISSTABLE_FREE(table->used); \
    SWISSTABLE_FREE(table->vals); \
    SWISSTABLE_FREE(table); \
} \
 \
static inline SwissTable_##name* swiss_##name##_init_with_capacity( \
        size_t capacity, bool uses_vals) { \
    SwissTable_##name *table = (SwissTable_##name*)SWISSTABLE_MALLOC(sizeof(SwissTable_##name)); \
    if (!table) return NULL; \
    (void)capacity; \
    table->capacity = (size_t)1 << (8 * sizeof(key_t)); \
    table->size = 0; \
    table->used = (uint8_t*)SWISSTABLE_MALLOC(table->capacity); \
    table->vals = uses_vals ? (val_t*)SWISSTABLE_MALLOC(table->capacity * sizeof(val_t)) : NULL; \
    if (!table->used || (uses_vals && !table->vals)) { \
        swiss_##name##_destroy(table); \
        return NULL; \
    } \
    memset(table->used, 0, table->capacity); \
    return table; \
} \
 \
static inline SwissTable_##name* swiss_##name##_init_with_hint(size_t n, bool uses_vals) { \
    return swiss_##name##_init_with_capacity(n, uses_vals); \
} \
 \
/* There is always room */ \
static inline bool swiss_##name##_spread_out( \
        SwissTable_##name *table, size_t seen, size_t n) { \
    (void)table; (void)seen; (void)n; \
    return true; \
} \
 \
static inline void swiss_##name##_clear(SwissTable_##name *table) { \
    memset(table->used, 0, table->capacity); \
    table->size = 0; \
} \
 \
static inline int swiss_##name##_insert(SwissTable_##name *table, key_t key, val_t val) { \
    size_t slot = (ukey_t)key; \
    int is_new = !table->used[slot]; \
    table->used[slot] = 1; \
    table->size += is_new; \
    table->vals[slot] = val; \
    return is_new; \
} \
 \
static inline int swiss_##name##_insert_key_only(SwissTable_##name *table, key_t key) { \
    size_t slot = (ukey_t)key; \
    /* Not writing for a known key avoids waiting for the last write. Without */ \
    /* the hint clang writes always, which is 3 times slower for booleans. */ \
    if (SWISS_LIKELY(table->used[slot])) return 0; \
    table->used[slot] = 1; \
    table->size++; \
    return 1; \
} \
 \
static inline int swiss_##name##_insert_if_absent( \
        SwissTable_##name *table, key_t key, val_t new_val, val_t *val_out) { \
    size_t slot = (ukey_t)key; \
    if (table->used[slot]) { \
        *val_out = table->vals[slot]; \
        return 0; \
    } \
    return swiss_##name##_insert(table, key, new_val); \
} \
 \
static inline int swiss_##name##_increment(SwissTable_##name *table, key_t key) { \
    if (table->used[(ukey_t)key]) { \
        table->vals[(ukey_t)key]++; \
        return 0; \
    } \
    return swiss_##name##_insert(table, key, 1); \
} \
 \
static inline bool swiss_##name##_contains(const SwissTable_##name *table, key_t key) { \
    return table->used[(ukey_t)key]; \
} \
 \
static inline bool swiss_##name##_get(const SwissTable_##name *table, key_t key, val_t *val_out) { \
    if (!table->used[(ukey_t)key]) return false; \
    *val_out = table->vals[(ukey_t)key]; \
    return true; \
} \
 \
static inline bool swiss_##name##_delete(SwissTable_##name *table, key_t key) { \
    bool found = table->used[(ukey_t)key]; \
    table->used[(ukey_t)key] = 0; \
    table->size -= found; \
    return found; \
} \
 \
static inline size_t swiss_##name##_iter_next(const SwissTable_##name *table, size_t slot) { \
    while (slot < table->capacity && !table->used[slot]) { \
        slot++; \
    } \
    return slot; \
} \
 \
static inline key_t swiss_##name##_key_at(const SwissTable_##name *table, size_t slot) { \
    (void)table; \
    return (key_t)(ukey_t)slot; \
} \
 \
static inline val_t swiss_##name##_val_at(const SwissTable_##name *table, size_t slot) { \
    return table->vals[slot]; \
}

/*
 * RANGE_TABLE_INIT - The same functions for integers that cover a small range
 *
 * Each integer of the range has a slot: no hash, no probe, no growth, and
 * neighbours share a cache line. Such tables are only made for a known range,
 * see find_range, and only have what the functions that use them need.
 * ukey_t is the unsigned type of the same size as key_t.
 */
#define RANGE_TABLE_INIT(name, key_t, ukey_t) \
typedef struct { \
    key_t low;        /* The key of the first slot */ \
    size_t capacity;  /* Number of integers in the range */ \
    uint8_t *used;    /* Whether a key is there, NULL if the table has values */ \
    uint32_t *vals;   /* Value + 1, or 0 if a key is not there */ \
} SwissTable_##name; \
 \
/* Find the range of n > 0 keys. Returns false if it has more than limit */ \
/* integers, for scattered keys after a few of them. */ \
static inline bool swiss_##name##_find_range( \
        const key_t *keys, size_t n, size_t limit, key_t *low, size_t *capacity) { \
    key_t min = keys[0], max = keys[0]; \
    ukey_t width = 0; \
    for (size_t i = 0; i < n;) { \
        size_t end = n - i > 4096 ? i + 4096 : n; \
        for (; i < end; i++) { \
            min = keys[i] < min ? keys[i] : min; \
            max = keys[i] > max ? keys[i] : max; \
        } \
        width = (ukey_t)((ukey_t)max - (ukey_t)min); \
        if (width >= limit) return false; \
    } \
    *low = min; \
    *capacity = (size_t)width + 1; \
    return true; \
} \
 \
static inline void swiss_##name##_destroy(SwissTable_##name *table) { \
    if (!table) return; \
    free(table->used); \
    free(table->vals); \
    free(table); \
} \
 \
/* The values must be less than 2^32 - 1 */ \
static inline SwissTable_##name* swiss_##name##_init( \
        key_t low, size_t capacity, bool uses_vals) { \
    SwissTable_##name *table = (SwissTable_##name*)calloc(1, sizeof(SwissTable_##name)); \
    if (!table) return NULL; \
    table->low = low; \
    table->capacity = capacity; \
    if (uses_vals) { \
        table->vals = (uint32_t*)calloc(capacity, sizeof(uint32_t)); \
    } else { \
        table->used = (uint8_t*)calloc(capacity, 1); \
    } \
    if (!table->vals && !table->used) { \
        swiss_##name##_destroy(table); \
        return NULL; \
    } \
    return table; \
} \
 \
/* ukey_t, not size_t: the distance of a key out of the range must not be cut \
   to 32 bits */ \
static inline ukey_t swiss_##name##_slot(const SwissTable_##name *table, key_t key) { \
    return (ukey_t)((ukey_t)key - (ukey_t)table->low); \
} \
 \
/* There is always room */ \
static inline bool swiss_##name##_spread_out( \
        SwissTable_##name *table, size_t seen, size_t n) { \
    (void)table; (void)seen; (void)n; \
    return true; \
} \
 \
static inline int swiss_##name##_insert_key_only(SwissTable_##name *table, key_t key) { \
    size_t slot = (size_t)swiss_##name##_slot(table, key); \
    int is_new = !table->used[slot]; \
    table->used[slot] = 1; \
    return is_new; \
} \
 \
static inline int swiss_##name##_insert_if_absent( \
        SwissTable_##name *table, key_t key, size_t new_val, size_t *val_out) { \
    size_t slot = (size_t)swiss_##name##_slot(table, key); \
    uint32_t val = table->vals[slot]; \
    if (val != 0) { \
        *val_out = val - 1; \
        return 0; \
    } \
    table->vals[slot] = (uint32_t)new_val + 1; \
    return 1; \
} \
 \
static inline int swiss_##name##_increment(SwissTable_##name *table, key_t key) { \
    size_t slot = (size_t)swiss_##name##_slot(table, key); \
    uint32_t val = table->vals[slot]; \
    table->vals[slot] = val + 1 + (val == 0); \
    return val == 0; \
} \
 \
/* The only function for keys that may be out of the range */ \
static inline bool swiss_##name##_contains(const SwissTable_##name *table, key_t key) { \
    ukey_t slot = swiss_##name##_slot(table, key); \
    return slot < table->capacity && table->used[slot]; \
} \
 \
static inline bool swiss_##name##_get( \
        const SwissTable_##name *table, key_t key, size_t *val_out) { \
    uint32_t val = table->vals[(size_t)swiss_##name##_slot(table, key)]; \
    *val_out = (size_t)val - 1; \
    return val != 0; \
}

#endif  /* PANDAS_SWISSTABLE_GENERIC_H */
