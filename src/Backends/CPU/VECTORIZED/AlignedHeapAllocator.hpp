#ifndef SIMLIB_ALIGNED_HEAP_ALLOCATOR_H
#define SIMLIB_ALIGNED_HEAP_ALLOCATOR_H

#include <cstdlib>
#include <string>
#include <stdexcept>
#include <string>

namespace simlib
{
template<typename T, size_t BOUNDARY>
struct AlignedHeapAllocator
{
  using value_type = T;
  using size_type  = size_t;

  static constexpr size_t alignment = BOUNDARY;

  AlignedHeapAllocator() = default;
  template<class U>
  AlignedHeapAllocator(const AlignedHeapAllocator<U, BOUNDARY>&)
  {}

  template<class U>
  struct rebind
  {
    using other = AlignedHeapAllocator<U, BOUNDARY>;
  };

  T* allocate(std::size_t n)
  {
    if (n == 0)
      throw std::runtime_error("AlignedHeapAllocator::allocate does not allow size 0 allocations.");
    void* pt(nullptr);
    std::size_t padded_bytes = n * sizeof(T);
    std::size_t byte_remainder  = padded_bytes % BOUNDARY;
    if (byte_remainder != 0)
      padded_bytes += BOUNDARY - byte_remainder;

#if __STDC_VERSION__ >= 201112L || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 16)
    pt = aligned_alloc(BOUNDARY, padded_bytes);
#else
    posix_memalign(&pt, BOUNDARY, padded_bytes);
#endif
    if (pt == nullptr)
      throw std::runtime_error("Allocation failed in AlignedHeapAllocator, requested size in bytes = " +
                               std::to_string(n * sizeof(T)));
    return static_cast<T*>(pt);
  }

  void deallocate(T* p, std::size_t n)
  {
    if (n == 0)
      throw std::runtime_error("AlignedHeapAllocator::deallocate does not allow size 0 allocations.");
    free(p);
  }
};

template<class T1, size_t ALIGN_LHS, class T2, size_t ALIGN_RHS>
bool operator==(const AlignedHeapAllocator<T1, ALIGN_LHS>&, const AlignedHeapAllocator<T2, ALIGN_RHS>&)
{ return ALIGN_LHS == ALIGN_RHS; }
template<class T1, size_t ALIGN_LHS, class T2, size_t ALIGN_RHS>
bool operator!=(const AlignedHeapAllocator<T1, ALIGN_LHS>&, const AlignedHeapAllocator<T2, ALIGN_RHS>&)
{ return ALIGN_LHS != ALIGN_RHS; }
}

#endif
