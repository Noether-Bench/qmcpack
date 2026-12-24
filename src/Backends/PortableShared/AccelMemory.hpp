
#ifndef SIMLIB_MEMORY_MANAGER_H
#define SIMLIB_MEMORY_MANAGER_H

#include "BackendKinds.hpp"

namespace simlib
{

namespace accel_ops
{

template<BackendKind PL>
class AccelMemory;

template<typename T, BackendKind PL>
class DeviceBufferImpl
{
public:
  using value_type = T;
  using size_type  = size_t;

  DeviceBufferImpl() = default;
  template<class U>
  DeviceBufferImpl(const DeviceBufferImpl<U, PL>&)
  {}

  template<class U>
  struct rebind
  {
    using other = DeviceBufferImpl<U, PL>;
  };

  T* allocate(std::size_t n)
  {
    void* pt;
    AccelMemory<PL>::acquireDevice(&pt, n * sizeof(T));
    AccelMemory<PL>::dev_mem_ledger_.recordAllocation(n * sizeof(T));
    return static_cast<T*>(pt);
  }

  void deallocate(T* p, std::size_t n)
  {
    AccelMemory<PL>::releaseDevice(p);
    AccelMemory<PL>::dev_mem_ledger_.recordRelease(n * sizeof(T));
  }

  template<class U, class... Args>
  static void construct(U* p, Args&&... args)
  {}

  template<class U>
  static void destroy(U* p)
  {}

  static void memcpy(T* dst, const T* src, size_t size) { AccelMemory<PL>::memcpy(dst, src, sizeof(T) * size); }
};

template<typename T, BackendKind PL>
struct HostBufferImpl
{
  using value_type = T;
  using size_type  = size_t;

  HostBufferImpl() = default;
  template<class U>
  HostBufferImpl(const HostBufferImpl<U, PL>&)
  {}

  template<class U>
  struct rebind
  {
    using other = HostBufferImpl<U, PL>;
  };

  T* allocate(std::size_t n)
  {
    void* pt;
    AccelMemory<PL>::acquireHost(&pt, n * sizeof(T));
    return static_cast<T*>(pt);
  }

  void deallocate(T* p, std::size_t) { AccelMemory<PL>::releaseHost(p); }
};

template<typename T, BackendKind PL, class BASE_ALLOC = std::allocator<T>>
struct PinnedBufferImpl : public BASE_ALLOC
{
  using value_type = typename BASE_ALLOC::value_type;
  using size_type  = typename BASE_ALLOC::size_type;

  PinnedBufferImpl() = default;
  template<class U, class V>
  PinnedBufferImpl(const PinnedBufferImpl<U, PL, V>&)
  {}

  template<class U>
  struct rebind
  {
    using other = PinnedBufferImpl<U, PL, typename std::allocator_traits<BASE_ALLOC>::template rebind_alloc<U>>;
  };

  value_type* allocate(std::size_t n)
  {
    static_assert(std::is_same<T, value_type>::value, "PinnedBufferImpl and BASE_ALLOC data types must agree!");
    value_type* pt = BASE_ALLOC::allocate(n);
    AccelMemory<PL>::pinHost(pt, n * sizeof(T));
    return pt;
  }

  void deallocate(value_type* pt, std::size_t n)
  {
    AccelMemory<PL>::unpinHost(pt);
    BASE_ALLOC::deallocate(pt, n);
  }
};
}

}

#endif
