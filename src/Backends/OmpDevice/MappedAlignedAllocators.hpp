

#ifndef SIMLIB_OFFLOAD_ALIGNED_ALLOCATOR_H
#define SIMLIB_OFFLOAD_ALIGNED_ALLOCATOR_H

#include <CPU/VECTORIZED/simd_default_allocator.hpp>
#include "MappedAllocator.hpp"
#include "PageLockedHostAllocator.h"

namespace simlib
{
template<typename T>
using AlignedMappedAllocator = MappedAllocator<T, simd_default_allocator<T>>;
template<typename T>
using PageLockedMappedAllocator = MappedAllocator<T, AlignedPageLockedHostAllocator<T>>;
template<typename T>
using DeviceResidentAllocator = DeviceBufferAllocator<T>;
}

#endif
