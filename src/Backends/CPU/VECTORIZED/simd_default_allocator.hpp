#ifndef SIMLIB_SIMD_DEFAULT_ALLOCATOR_H
#define SIMLIB_SIMD_DEFAULT_ALLOCATOR_H

#include <vector>
#include <cstdlib>
#include "config.h"
#include "AlignedHeapAllocator.hpp"

#if defined(__GNUC__)
  #define HINT_ALIGNED(x) (x) = (__typeof__(x)) __builtin_assume_aligned(x,MC_SIMD_ALIGNMENT)
#else
  #define HINT_ALIGNED(x)
#endif

namespace simlib
{
template<class T, size_t BOUNDARY = MC_SIMD_ALIGNMENT>
using simd_default_allocator = AlignedHeapAllocator<T, BOUNDARY>;
template<class T>
using simd_vector = std::vector<T, simd_default_allocator<T>>;

}

template<typename T, size_t BOUNDARY = MC_SIMD_ALIGNMENT>
inline size_t paddedElemCount(size_t n)
{
  constexpr size_t ND = BOUNDARY / sizeof(T);
  static_assert(BOUNDARY % sizeof(T) == 0, "paddedElemCount BOUNDARY must be a multiple of sizeof(T)");
  return ((n + ND - 1) / ND) * ND;
}

template<typename T, size_t BOUNDARY = MC_SIMD_ALIGNMENT>
inline size_t elemsPerAlignUnit()
{
  static_assert(BOUNDARY % sizeof(T) == 0, "paddedElemCount BOUNDARY must be a multiple of sizeof(T)");
  return BOUNDARY / sizeof(T);
}

#endif
