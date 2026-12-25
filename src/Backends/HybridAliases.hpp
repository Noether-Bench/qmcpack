
#ifndef SIMLIB_HYBRID_ALIASES_HPP
#define SIMLIB_HYBRID_ALIASES_HPP

#include <config.h>
#include "PageLockedHostAllocator.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
namespace simlib
{
template<typename T>
using UnpinnedHybridAllocator = AlignedMappedAllocator<T>;
template<typename T>
using PinnedHybridAllocator = PageLockedMappedAllocator<T>;
}

#endif
