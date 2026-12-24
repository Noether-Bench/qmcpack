

#ifndef SIMLIB_PAGE_LOCKED_ALLOCATOR_H
#define SIMLIB_PAGE_LOCKED_ALLOCATOR_H

#include <memory>
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "ActiveVendor.hpp"
#include "AllocatorAliases.hpp"

namespace simlib
{
template<typename T>
using PageLockedHostAllocator = accel_ops::AccelMemory<ActiveVendor>::PinnedBufAllocator<T>;
template<typename T, size_t BOUNDARY = MC_SIMD_ALIGNMENT>
using AlignedPageLockedHostAllocator = accel_ops::AccelMemory<ActiveVendor>::PinnedBufAllocator<T, simd_default_allocator<T, BOUNDARY>>;
}

#endif
