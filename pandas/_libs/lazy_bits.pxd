# Bits of eight bytes at a time
from libc.stdint cimport (
    int64_t,
    uint64_t,
)


cdef extern from *:
    """
    #ifndef PANDAS_LAZY_BITS
    #define PANDAS_LAZY_BITS
    #include <stdint.h>
    #include <string.h>
    #if defined(_MSC_VER) && !defined(__clang__)
    #define LAZY_BITS_INLINE static __inline
    #else
    /* (clang warns of those that a module does not use) */
    #define LAZY_BITS_INLINE static inline __attribute__((unused))
    #endif
    LAZY_BITS_INLINE uint64_t lazy_eight_bytes(const void *p) {
        uint64_t x;
        memcpy(&x, p, 8);
        #if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        x = __builtin_bswap64(x);
        #endif
        return x;
    }
    LAZY_BITS_INLINE int64_t lazy_bits_of(double value) {
        int64_t x;
        memcpy(&x, &value, 8);
        return x;
    }
    LAZY_BITS_INLINE int lazy_lowest_bit(uint64_t x) {
        #if defined(_MSC_VER) && !defined(__clang__)
        int i = 0;
        while (!(x & 0xFF)) { x >>= 8; i += 8; }
        while (!(x & 1)) { x >>= 1; i++; }
        return i;
        #else
        return __builtin_ctzll(x);
        #endif
    }
    #endif
    """
    # Those from ``p`` on, the first as the lowest
    uint64_t eight_bytes "lazy_eight_bytes" (const void* p) noexcept nogil
    # The place of the lowest bit that is set; one must be
    int lowest_bit "lazy_lowest_bit" (uint64_t x) noexcept nogil
    # Those of a float. (To read an array of floats through a pointer to integers is
    # undefined in C: the compiler may do it before the array is written.)
    int64_t bits_of "lazy_bits_of" (double value) noexcept nogil
