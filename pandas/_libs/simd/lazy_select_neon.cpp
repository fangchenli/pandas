/*
Copyright (c) 2026, PyData Development Team
All rights reserved.

Distributed under the terms of the BSD Simplified License.

The full license is in the LICENSE file, distributed with this software.
*/

// NEON is part of every AArch64 CPU, so this needs no flag of its own and
// no check at run time.

#define LAZY_SELECT_ARCH xsimd::neon64
#define LAZY_SELECT_NAME(fn) pandas_lazy_neon_##fn
#include "lazy_select_arch.h"
