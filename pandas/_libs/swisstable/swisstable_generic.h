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
 *   ctrl: capacity + 16 bytes (the first 16 are mirrored at the end)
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
#elif defined(__GNUC__) || defined(__clang__)
  #define SWISS_ALWAYS_INLINE inline __attribute__((always_inline))
#else
  #define SWISS_ALWAYS_INLINE inline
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
    size_t capacity;      /* Must be power of 2, >= 16 */ \
    size_t size;          /* Number of elements */ \
    size_t deleted;       /* Number of tombstones (deleted slots) */ \
    size_t growth_left;   /* Elements until resize */ \
    size_t mask;          /* capacity - 1 (for fast modulo) */ \
    int8_t *ctrl; \
    key_t *keys; \
    val_t *vals; \
} SwissTable_##name; \
\
/* Initialize empty table */ \
static inline SwissTable_##name* swiss_##name##_init(void) { \
    SwissTable_##name *table = (SwissTable_##name*)SWISSTABLE_MALLOC(sizeof(SwissTable_##name)); \
    if (!table) return NULL; \
    table->capacity = 0; \
    table->size = 0; \
    table->deleted = 0; \
    table->growth_left = 0; \
    table->mask = 0; \
    table->ctrl = NULL; \
    table->keys = NULL; \
    table->vals = NULL; \
    return table; \
} \
\
/* Destroy table and free memory */ \
static inline void swiss_##name##_destroy(SwissTable_##name *table) { \
    if (!table) return; \
    SWISSTABLE_FREE(table->ctrl); \
    SWISSTABLE_FREE(table->keys); \
    SWISSTABLE_FREE(table->vals); \
    SWISSTABLE_FREE(table); \
} \
\
/* Initialize with specific capacity */ \
static inline SwissTable_##name* swiss_##name##_init_with_capacity(size_t capacity) { \
    SwissTable_##name *table = swiss_##name##_init(); \
    if (!table) return NULL; \
    if (capacity > 0) { \
        capacity = normalize_capacity(capacity); \
        table->ctrl = (int8_t*)SWISSTABLE_MALLOC(capacity + 16); \
        table->keys = (key_t*)SWISSTABLE_MALLOC(capacity * sizeof(key_t)); \
        table->vals = (val_t*)SWISSTABLE_MALLOC(capacity * sizeof(val_t)); \
        if (!table->ctrl || !table->keys || !table->vals) { \
            swiss_##name##_destroy(table); \
            return NULL; \
        } \
        memset(table->ctrl, CTRL_EMPTY, capacity + 16); \
        table->capacity = capacity; \
        table->mask = capacity - 1; \
        table->growth_left = capacity_to_growth(capacity); \
    } \
    return table; \
} \
\
/* Clear all elements but keep capacity */ \
static inline void swiss_##name##_clear(SwissTable_##name *table) { \
    if (!table || table->capacity == 0) return; \
    memset(table->ctrl, CTRL_EMPTY, table->capacity + 16); \
    table->size = 0; \
    table->deleted = 0; \
    table->growth_left = capacity_to_growth(table->capacity); \
} \
\
/* Find position of key (returns capacity if not found) */ \
static inline size_t swiss_##name##_find(const SwissTable_##name *table, key_t key) { \
    if (table->capacity == 0) { \
        return table->capacity; \
    } \
    uint64_t hash = hash_fn(key); \
    int8_t h2 = swiss_h2(hash); \
    size_t index = hash & table->mask; \
    int8_t ctrl = table->ctrl[index]; \
    /* Fast path: first slot is empty (key not in table) */ \
    if (ctrl == CTRL_EMPTY) { \
        return table->capacity; \
    } \
    /* Fast path: first slot matches */ \
    if (ctrl == h2 && equal_fn(table->keys[index], key)) { \
        return index; \
    } \
    /* SIMD path: scan groups */ \
    ProbeSeq seq; \
    probe_seq_init(&seq, hash, table->mask); \
    bool first_group = true; \
    while (true) { \
        size_t offset = probe_seq_offset(&seq); \
        Group g = group_load(&table->ctrl[offset]); \
        uint16_t match_mask = group_match(g, h2); \
        /* Skip already-checked first slot (index) on first group */ \
        /* Compute relative position within the group */ \
        if (first_group) { \
            size_t rel = (index - offset) & table->mask; \
            if (rel < 16) { \
                match_mask &= (uint16_t)~((uint16_t)1u << (uint16_t)rel); \
            } \
            first_group = false; \
        } \
        while (match_mask != 0) { \
            int bit = countr_zero(match_mask); \
            size_t idx = (offset + bit) & table->mask; \
            if (equal_fn(table->keys[idx], key)) { \
                return idx; \
            } \
            match_mask &= match_mask - 1; \
        } \
        if (group_match_empty(g) != 0) { \
            return table->capacity; \
        } \
        probe_seq_next(&seq); \
    } \
} \
\
/* Forward declaration for resize */ \
static inline bool swiss_##name##_resize(SwissTable_##name *table, size_t new_capacity); \
\
/* Insert or update key-value pair */ \
/* Returns: 0 if key already existed (updated), 1 if newly inserted, -1 on error */ \
static inline int swiss_##name##_insert(SwissTable_##name *table, key_t key, val_t val) { \
    if (table->growth_left == 0) { \
        size_t new_capacity = swiss_grown_capacity(table->capacity, table->size); \
        if (!swiss_##name##_resize(table, new_capacity)) { \
            return -1; \
        } \
    } \
    uint64_t hash = hash_fn(key); \
    int8_t h2 = swiss_h2(hash); \
    size_t index = hash & table->mask; \
    int8_t c0 = table->ctrl[index]; \
    /* Fast path: check if first slot is empty (common case for sparse tables) */ \
    if (c0 == CTRL_EMPTY) { \
        table->ctrl[index] = h2; \
        table->keys[index] = key; \
        table->vals[index] = val; \
        table->size++; \
        table->growth_left--; \
        if (index < 16) { \
            table->ctrl[table->capacity + index] = h2; \
        } \
        return 1; \
    } \
    /* Fast path: check if first slot has matching key */ \
    if (c0 == h2 && equal_fn(table->keys[index], key)) { \
        table->vals[index] = val; \
        return 0; \
    } \
    /* Slow path: need to check for existing key or find another empty slot */ \
    ProbeSeq seq; \
    probe_seq_init(&seq, hash, table->mask); \
    bool first_group = true; \
    while (true) { \
        size_t offset = probe_seq_offset(&seq); \
        Group g = group_load(&table->ctrl[offset]); \
        uint16_t match_mask = group_match(g, h2); \
        /* Skip already-checked first slot (index) on first group */ \
        /* Compute relative position within the group */ \
        if (first_group) { \
            size_t rel = (index - offset) & table->mask; \
            if (rel < 16) { \
                match_mask &= (uint16_t)~((uint16_t)1u << (uint16_t)rel); \
            } \
            first_group = false; \
        } \
        while (match_mask != 0) { \
            int bit = countr_zero(match_mask); \
            size_t idx = (offset + bit) & table->mask; \
            if (equal_fn(table->keys[idx], key)) { \
                table->vals[idx] = val; \
                return 0; \
            } \
            match_mask &= match_mask - 1; \
        } \
        uint16_t empty_mask = group_match_empty(g); \
        if (empty_mask != 0) { \
            int bit = countr_zero(empty_mask); \
            size_t idx = (offset + bit) & table->mask; \
            table->ctrl[idx] = h2; \
            table->keys[idx] = key; \
            table->vals[idx] = val; \
            table->size++; \
            table->growth_left--; \
            if (idx < 16) { \
                table->ctrl[table->capacity + idx] = h2; \
            } \
            return 1; \
        } \
        probe_seq_next(&seq); \
    } \
} \
\
/* Resize table to new capacity */ \
static inline bool swiss_##name##_resize(SwissTable_##name *table, size_t new_capacity) { \
    new_capacity = normalize_capacity(new_capacity); \
    SwissTable_##name *new_table = swiss_##name##_init_with_capacity(new_capacity); \
    if (!new_table) return false; \
    for (size_t i = 0; i < table->capacity; i++) { \
        if (is_full(table->ctrl[i])) { \
            key_t key = table->keys[i]; \
            val_t val = table->vals[i]; \
            uint64_t hash = hash_fn(key); \
            int8_t h2 = swiss_h2(hash); \
            ProbeSeq seq; \
            probe_seq_init(&seq, hash, new_capacity - 1); \
            while (true) { \
                size_t offset = probe_seq_offset(&seq); \
                Group g = group_load(&new_table->ctrl[offset]); \
                uint16_t empty_mask = group_match_empty(g); \
                if (empty_mask != 0) { \
                    int bit = countr_zero(empty_mask); \
                    size_t index = (offset + bit) & (new_capacity - 1); \
                    new_table->ctrl[index] = h2; \
                    /* Probes near the end read the mirrored bytes, so they */ \
                    /* must be current while rehashing, not only afterwards */ \
                    if (index < 16) { \
                        new_table->ctrl[new_capacity + index] = h2; \
                    } \
                    new_table->keys[index] = key; \
                    new_table->vals[index] = val; \
                    new_table->size++; \
                    break; \
                } \
                probe_seq_next(&seq); \
            } \
        } \
    } \
    SWISSTABLE_FREE(table->ctrl); \
    SWISSTABLE_FREE(table->keys); \
    SWISSTABLE_FREE(table->vals); \
    table->capacity = new_table->capacity; \
    table->size = new_table->size; \
    table->deleted = 0; /* tombstones are not copied */ \
    table->growth_left = capacity_to_growth(new_capacity) - new_table->size; \
    table->mask = table->capacity - 1; \
    table->ctrl = new_table->ctrl; \
    table->keys = new_table->keys; \
    table->vals = new_table->vals; \
    SWISSTABLE_FREE(new_table); \
    return true; \
} \
\
/* Delete key from table */ \
/* Returns: true if key was found and deleted, false if not found */ \
static inline bool swiss_##name##_delete(SwissTable_##name *table, key_t key) { \
    size_t index = swiss_##name##_find(table, key); \
    if (index == table->capacity) { \
        return false; \
    } \
    table->ctrl[index] = CTRL_DELETED; \
    if (index < 16) { \
        table->ctrl[table->capacity + index] = CTRL_DELETED; \
    } \
    table->size--; \
    table->deleted++; \
    /* growth_left is not given back: probes stop only at an EMPTY slot, so */ \
    /* tombstones count towards the load until the next rehash drops them */ \
    return true; \
} \
\
/* Lookup value by key */ \
/* Returns: true if found (value written to *val_out), false if not found */ \
static inline bool swiss_##name##_get(const SwissTable_##name *table, key_t key, val_t *val_out) { \
    size_t index = swiss_##name##_find(table, key); \
    if (index == table->capacity) { \
        return false; \
    } \
    if (val_out) { \
        *val_out = table->vals[index]; \
    } \
    return true; \
} \
\
/* Check if key exists */ \
static inline bool swiss_##name##_contains(const SwissTable_##name *table, key_t key) { \
    return swiss_##name##_find(table, key) != table->capacity; \
} \
\
/* Iteration support - get next valid index */ \
/* Start with index = 0, call repeatedly until returns capacity */ \
static inline size_t swiss_##name##_iter_next(const SwissTable_##name *table, size_t index) { \
    while (index < table->capacity) { \
        if (is_full(table->ctrl[index])) { \
            return index; \
        } \
        index++; \
    } \
    return table->capacity; \
} \
\
/* Get key at index (for iteration) */ \
static inline key_t swiss_##name##_key_at(const SwissTable_##name *table, size_t index) { \
    return table->keys[index]; \
} \
\
/* Get value at index (for iteration) */ \
static inline val_t swiss_##name##_val_at(const SwissTable_##name *table, size_t index) { \
    return table->vals[index]; \
} \
\
/* Insert key only (no value) - for unique without return_inverse */ \
/* Returns: 1 if newly inserted, 0 if key exists, -1 on memory error */ \
static SWISS_ALWAYS_INLINE int swiss_##name##_insert_key_only(SwissTable_##name *table, key_t key) { \
    if (table->growth_left == 0) { \
        size_t new_capacity = swiss_grown_capacity(table->capacity, table->size); \
        if (!swiss_##name##_resize(table, new_capacity)) { \
            return -1; \
        } \
    } \
    uint64_t hash = hash_fn(key); \
    int8_t h2 = swiss_h2(hash); \
    size_t index = hash & table->mask; \
    int8_t c0 = table->ctrl[index]; \
    /* Fast path: check if first slot is empty */ \
    if (c0 == CTRL_EMPTY) { \
        table->ctrl[index] = h2; \
        table->keys[index] = key; \
        table->size++; \
        table->growth_left--; \
        if (index < 16) { \
            table->ctrl[table->capacity + index] = h2; \
        } \
        return 1; \
    } \
    /* Fast path: check if first slot has matching key */ \
    if (c0 == h2 && equal_fn(table->keys[index], key)) { \
        return 0; \
    } \
    /* Slow path: SIMD group operations */ \
    ProbeSeq seq; \
    probe_seq_init(&seq, hash, table->mask); \
    bool first_group = true; \
    while (true) { \
        size_t offset = probe_seq_offset(&seq); \
        Group g = group_load(&table->ctrl[offset]); \
        uint16_t match_mask = group_match(g, h2); \
        /* Skip already-checked first slot (index) on first group */ \
        /* Compute relative position within the group */ \
        if (first_group) { \
            size_t rel = (index - offset) & table->mask; \
            if (rel < 16) { \
                match_mask &= (uint16_t)~((uint16_t)1u << (uint16_t)rel); \
            } \
            first_group = false; \
        } \
        while (match_mask != 0) { \
            int bit = countr_zero(match_mask); \
            size_t idx = (offset + bit) & table->mask; \
            if (equal_fn(table->keys[idx], key)) { \
                return 0; \
            } \
            match_mask &= match_mask - 1; \
        } \
        uint16_t empty_mask = group_match_empty(g); \
        if (empty_mask != 0) { \
            int bit = countr_zero(empty_mask); \
            size_t idx = (offset + bit) & table->mask; \
            table->ctrl[idx] = h2; \
            table->keys[idx] = key; \
            table->size++; \
            table->growth_left--; \
            if (idx < 16) { \
                table->ctrl[table->capacity + idx] = h2; \
            } \
            return 1; \
        } \
        probe_seq_next(&seq); \
    } \
} \
\
/* Insert if key doesn't exist, return existing value if it does */ \
/* Returns: 1 if newly inserted, 0 if key exists (existing value in *val_out) */ \
/* Returns: -1 on memory allocation error */ \
/* On insert, sets value to new_val; on existing, writes existing to *val_out */ \
static SWISS_ALWAYS_INLINE int swiss_##name##_insert_if_absent(SwissTable_##name *table, key_t key, val_t new_val, val_t *val_out) { \
    if (table->growth_left == 0) { \
        size_t new_capacity = swiss_grown_capacity(table->capacity, table->size); \
        if (!swiss_##name##_resize(table, new_capacity)) { \
            return -1; \
        } \
    } \
    uint64_t hash = hash_fn(key); \
    int8_t h2 = swiss_h2(hash); \
    size_t index = hash & table->mask; \
    int8_t c0 = table->ctrl[index]; \
    /* Fast path: check if first slot is empty (common case for unique values) */ \
    if (c0 == CTRL_EMPTY) { \
        table->ctrl[index] = h2; \
        table->keys[index] = key; \
        table->vals[index] = new_val; \
        table->size++; \
        table->growth_left--; \
        if (index < 16) { \
            table->ctrl[table->capacity + index] = h2; \
        } \
        return 1; \
    } \
    /* Fast path: check if first slot has matching key */ \
    if (c0 == h2 && equal_fn(table->keys[index], key)) { \
        if (val_out) *val_out = table->vals[index]; \
        return 0; \
    } \
    /* SIMD search */ \
    ProbeSeq seq; \
    probe_seq_init(&seq, hash, table->mask); \
    bool first_group = true; \
    while (true) { \
        size_t offset = probe_seq_offset(&seq); \
        Group g = group_load(&table->ctrl[offset]); \
        uint16_t match_mask = group_match(g, h2); \
        /* Skip already-checked first slot (index) on first group */ \
        /* Compute relative position within the group */ \
        if (first_group) { \
            size_t rel = (index - offset) & table->mask; \
            if (rel < 16) { \
                match_mask &= (uint16_t)~((uint16_t)1u << (uint16_t)rel); \
            } \
            first_group = false; \
        } \
        while (match_mask != 0) { \
            int bit = countr_zero(match_mask); \
            size_t idx = (offset + bit) & table->mask; \
            if (equal_fn(table->keys[idx], key)) { \
                if (val_out) *val_out = table->vals[idx]; \
                return 0; \
            } \
            match_mask &= match_mask - 1; \
        } \
        uint16_t empty_mask = group_match_empty(g); \
        if (empty_mask != 0) { \
            int bit = countr_zero(empty_mask); \
            size_t idx = (offset + bit) & table->mask; \
            table->ctrl[idx] = h2; \
            table->keys[idx] = key; \
            table->vals[idx] = new_val; \
            table->size++; \
            table->growth_left--; \
            if (idx < 16) { \
                table->ctrl[table->capacity + idx] = h2; \
            } \
            return 1; \
        } \
        probe_seq_next(&seq); \
    } \
}

#endif  /* PANDAS_SWISSTABLE_GENERIC_H */
