# Memory for buffers of the lazy engine's other modules, from the same blocks as that of
# its NumPy columns
cdef void *take_memory(size_t size) noexcept nogil
cdef void give_memory(void *ptr) noexcept nogil
