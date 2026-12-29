"""
Memory of large NumPy columns, used again by the next columns of a query.

A large array is memory fresh from the operating system, which clears each page when
it is first written, and takes it back when the array is freed. A query makes and
frees many: more than half of the processor time of TPC-DS q5 at scale 10 went there.
While a query runs, its arrays come from the handler here (``PyDataMem_SetHandler``),
which keeps the blocks that are freed for arrays to come.
"""

from cpython.pycapsule cimport (
    PyCapsule_GetName,
    PyCapsule_GetPointer,
    PyCapsule_New,
)
from cpython.pythread cimport (
    PyThread_acquire_lock,
    PyThread_allocate_lock,
    PyThread_release_lock,
    PyThread_type_lock,
    WAIT_LOCK,
)
from libc.stdint cimport (
    uint8_t,
    uintptr_t,
)
from libc.stdlib cimport (
    free,
    malloc,
)
from libc.string cimport (
    memcpy,
    memset,
    strcmp,
    strcpy,
)

import numpy as np

cimport numpy as cnp

cnp.import_array()

cdef extern from "numpy/arrayobject.h":
    ctypedef struct PyDataMemAllocator:
        void *ctx
        void *(*malloc)(void *ctx, size_t size) noexcept nogil
        void *(*calloc)(void *ctx, size_t nelem, size_t elsize) noexcept nogil
        void *(*realloc)(void *ctx, void *ptr, size_t new_size) noexcept nogil
        void (*free)(void *ctx, void *ptr, size_t size) noexcept nogil

    ctypedef struct PyDataMem_Handler:
        char name[127]
        uint8_t version
        PyDataMemAllocator allocator

    object PyDataMem_SetHandler(object handler)
    object PyDataMem_GetHandler()

cdef extern from "Python.h":
    ctypedef struct PyThreadState:
        pass

    int PyGILState_Check() noexcept nogil
    PyThreadState *PyEval_SaveThread() noexcept nogil
    void PyEval_RestoreThread(PyThreadState *state) noexcept nogil

cdef extern from *:
    """
    #if defined(__linux__) || defined(__APPLE__)
    #include <sys/mman.h>
    #define LAZY_MEMORY_KEPT 1
    static void *lazy_memory_map(size_t size, int huge) {
        void *found = mmap(NULL, size, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (found == MAP_FAILED) return NULL;
    #ifdef MADV_HUGEPAGE
        if (huge) madvise(found, size, MADV_HUGEPAGE);
    #else
        (void)huge;
    #endif
        return found;
    }
    static void lazy_memory_unmap(void *ptr, size_t size) { munmap(ptr, size); }
    #else
    #define LAZY_MEMORY_KEPT 0
    static void *lazy_memory_map(size_t size, int huge) {
        (void)size;
        (void)huge;
        return NULL;
    }
    static void lazy_memory_unmap(void *ptr, size_t size) {
        (void)ptr;
        (void)size;
    }
    #endif
    """
    int LAZY_MEMORY_KEPT
    void *lazy_memory_map(size_t size, int huge) noexcept nogil
    void lazy_memory_unmap(void *ptr, size_t size) noexcept nogil


# Blocks smaller than this are the C library's. A block is whole pages, so that a
# pointer tells (by its last bits) that it can be one of these.
cdef enum:
    LEAST = 1 << 18
    PAGE = 1 << 16
    HUGE = 1 << 22
    # up to this size a used block is cleared for ``np.zeros``; larger ones are new, as
    # tables of keys often are, of which few places are written
    CLEARED = 1 << 28
    SLOTS = 4096
    # NumPy asks for memory with the GIL held. The other threads get it while a block
    # of this size is cleared, or comes from or goes back to the system.
    LONG = 1 << 20

cdef struct Block:
    void *ptr
    size_t size
    Block *next

cdef:
    PyThread_type_lock _lock = PyThread_allocate_lock()
    Block *_used[SLOTS]  # the blocks of arrays, by address
    Block *_idle = NULL  # freed ones, the last one first
    size_t _idle_bytes = 0
    size_t _most_idle = 0
    int _huge = 0
    PyDataMemAllocator _plain  # NumPy's own
    PyDataMem_Handler _handler

memset(_used, 0, sizeof(_used))


cdef inline int _slot(void *ptr) noexcept nogil:
    cdef uintptr_t at = <uintptr_t>ptr >> 12
    return <int>((at ^ (at >> 12)) & (SLOTS - 1))


cdef inline bint _may_be_block(void *ptr) noexcept nogil:
    return (<uintptr_t>ptr & 4095) == 0


cdef inline PyThreadState *_let_others(size_t size) noexcept nogil:
    """Release the GIL, if this thread has it, before work on ``size`` bytes. What to
    give to ``_go_on`` after."""
    if size < LONG or not PyGILState_Check():
        return NULL
    return PyEval_SaveThread()


cdef inline void _go_on(PyThreadState *state) noexcept nogil:
    if state != NULL:
        PyEval_RestoreThread(state)


cdef inline size_t _rounded(size_t size) noexcept nogil:
    """``size`` as one of eight sizes between two powers of two."""
    cdef size_t step = PAGE
    while step * 16 < size:
        step *= 2
    return (size + step - 1) // step * step


cdef Block *_from_idle(size_t size) noexcept nogil:
    """The smallest idle block for ``size`` bytes, at most twice as large. (With the
    lock held.)"""
    cdef:
        Block **link = &_idle
        Block **best = NULL
        Block *found
    global _idle_bytes
    while link[0] != NULL:
        if size <= link[0].size <= 2 * size and (
            best == NULL or link[0].size < best[0].size
        ):
            best = link
            if link[0].size == size:
                break
        link = &link[0].next
    if best == NULL:
        return NULL
    found = best[0]
    best[0] = found.next
    _idle_bytes -= found.size
    return found


cdef void *_block(size_t size, bint cleared) noexcept nogil:
    cdef:
        Block *block = NULL
        PyThreadState *state
        int at
    if size > (<size_t>1 << 60):
        return NULL
    size = _rounded(size)
    if not cleared or size <= CLEARED:
        PyThread_acquire_lock(_lock, WAIT_LOCK)
        block = _from_idle(size)
        PyThread_release_lock(_lock)
        if block != NULL and cleared:
            state = _let_others(size)
            memset(block.ptr, 0, size)
            _go_on(state)
    if block == NULL:
        block = <Block *>malloc(sizeof(Block))
        if block == NULL:
            return NULL
        block.size = size
        state = _let_others(size)
        block.ptr = lazy_memory_map(size, _huge and size >= HUGE)
        if block.ptr == NULL:
            _give_back_idle()
            block.ptr = lazy_memory_map(size, _huge and size >= HUGE)
        _go_on(state)
        if block.ptr == NULL:
            free(block)
            return NULL
    at = _slot(block.ptr)
    PyThread_acquire_lock(_lock, WAIT_LOCK)
    block.next = _used[at]
    _used[at] = block
    PyThread_release_lock(_lock)
    return block.ptr


cdef Block *_find(void *ptr, bint take) noexcept nogil:
    """The block at ``ptr``, NULL for memory of the C library; with ``take`` no longer
    among those in use. (With the lock held.)"""
    cdef:
        Block **link = &_used[_slot(ptr)]
        Block *found
    while link[0] != NULL:
        found = link[0]
        if found.ptr == ptr:
            if take:
                link[0] = found.next
            return found
        link = &found.next
    return NULL


cdef Block *_beyond_most() noexcept nogil:
    """Take the idle blocks that were freed longest ago off the list, as far as it holds
    more than it may. (With the lock held.)"""
    cdef:
        Block **link = &_idle
        Block *found
        size_t kept = 0
    global _idle_bytes
    while link[0] != NULL and kept + link[0].size <= _most_idle:
        kept += link[0].size
        link = &link[0].next
    found = link[0]
    link[0] = NULL
    _idle_bytes = kept
    return found


cdef size_t _unmap(Block *block) noexcept nogil:
    """Give a list of blocks to the operating system; their bytes."""
    cdef:
        Block *after
        size_t given = 0
        PyThreadState *state = NULL if block == NULL else _let_others(block.size)
    while block != NULL:
        after = block.next
        given += block.size
        lazy_memory_unmap(block.ptr, block.size)
        free(block)
        block = after
    _go_on(state)
    return given


cdef size_t _give_back_idle() noexcept nogil:
    cdef Block *block
    global _idle, _idle_bytes
    PyThread_acquire_lock(_lock, WAIT_LOCK)
    block = _idle
    _idle = NULL
    _idle_bytes = 0
    PyThread_release_lock(_lock)
    return _unmap(block)


cdef void *_malloc(void *ctx, size_t size) noexcept nogil:
    if size < LEAST:
        return _plain.malloc(_plain.ctx, size)
    return _block(size, False)


cdef void *_calloc(void *ctx, size_t nelem, size_t elsize) noexcept nogil:
    if elsize != 0 and nelem > (<size_t>1 << 60) // elsize:
        return NULL
    if nelem * elsize < LEAST:
        return _plain.calloc(_plain.ctx, nelem, elsize)
    return _block(nelem * elsize, True)


cdef bint _freed(void *ptr) noexcept nogil:
    """Keep the block at ``ptr`` for others; False if there is none."""
    cdef Block *block = NULL
    global _idle, _idle_bytes
    if ptr == NULL or not _may_be_block(ptr):
        return False
    PyThread_acquire_lock(_lock, WAIT_LOCK)
    block = _find(ptr, True)
    if block == NULL:
        PyThread_release_lock(_lock)
        return False
    block.next = NULL
    if block.size <= _most_idle:
        block.next = _idle
        _idle = block
        _idle_bytes += block.size
        block = _beyond_most() if _idle_bytes > _most_idle else NULL
    PyThread_release_lock(_lock)
    _unmap(block)
    return True


cdef void _free(void *ctx, void *ptr, size_t size) noexcept nogil:
    if not _freed(ptr):
        _plain.free(_plain.ctx, ptr, size)


cdef void *take_memory(size_t size) noexcept nogil:
    """``malloc``, of a kept block if one is long enough."""
    if size < LEAST or not LAZY_MEMORY_KEPT:
        return malloc(size)
    return _block(size, False)


cdef void give_memory(void *ptr) noexcept nogil:
    """``free`` of what ``take_memory`` gave."""
    if not _freed(ptr):
        free(ptr)


cdef void *_realloc(void *ctx, void *ptr, size_t new_size) noexcept nogil:
    cdef:
        Block *block = NULL
        size_t size
        void *out
    if ptr == NULL:
        return _malloc(ctx, new_size)
    if _may_be_block(ptr):
        PyThread_acquire_lock(_lock, WAIT_LOCK)
        block = _find(ptr, False)
        size = 0 if block == NULL else block.size
        PyThread_release_lock(_lock)
    if block == NULL:
        return _plain.realloc(_plain.ctx, ptr, new_size)
    if new_size <= size:
        return ptr
    out = _malloc(ctx, new_size)
    if out != NULL:
        memcpy(out, ptr, size)
        _free(ctx, ptr, size)
    return out


cdef object _capsule = None


cdef bint _set_up() except -1:
    """Make the handler, over the one that NumPy has now; False if that is not its
    own."""
    global _capsule, _plain, _huge
    if _capsule is not None:
        return True
    cdef:
        object now = PyDataMem_GetHandler()
        PyDataMem_Handler *numpys = <PyDataMem_Handler *>PyCapsule_GetPointer(
            now, PyCapsule_GetName(now)
        )
    if not LAZY_MEMORY_KEPT or strcmp(numpys.name, b"default_allocator") != 0:
        return False
    _plain = numpys.allocator
    _huge = bool(np._core.multiarray._get_madvise_hugepage())
    strcpy(_handler.name, b"pandas_lazy")
    _handler.version = 1
    _handler.allocator.ctx = NULL
    _handler.allocator.malloc = _malloc
    _handler.allocator.calloc = _calloc
    _handler.allocator.realloc = _realloc
    _handler.allocator.free = _free
    _capsule = PyCapsule_New(<void *>&_handler, b"mem_handler", NULL)
    return True


def use_kept_memory():
    """Take the large arrays of this thread's context from here. What to give to
    ``use_memory_of`` afterwards; None if NumPy's handler was replaced by another."""
    if not _set_up():
        return None
    return PyDataMem_SetHandler(_capsule)


def use_memory_of(handler):
    PyDataMem_SetHandler(handler)


def keep_idle(size_t most):
    """Keep up to ``most`` bytes of freed blocks from now on."""
    global _most_idle
    _most_idle = most


def give_back_idle():
    """Give the freed blocks to the operating system; their bytes."""
    cdef size_t given
    with nogil:
        given = _give_back_idle()
    return given


def idle_bytes():
    return _idle_bytes


def before_fork():
    """Let no other thread change the lists while the process is copied."""
    with nogil:
        PyThread_acquire_lock(_lock, WAIT_LOCK)


def after_fork():
    PyThread_release_lock(_lock)
