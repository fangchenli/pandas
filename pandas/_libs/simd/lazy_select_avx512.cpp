/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// Compiled with AVX-512F enabled; reached only through lazy_select.cpp
// after it has checked the CPU.

#define LAZY_SELECT_ARCH xsimd::avx512f
#define LAZY_SELECT_NAME(fn) pandas_lazy_avx512_##fn
#include "lazy_select_arch.h"
