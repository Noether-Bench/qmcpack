#ifndef SIMLIB_OFFLOAD_ALLOCATOR_H
#define SIMLIB_OFFLOAD_ALLOCATOR_H

#include <memory>
#include <type_traits>
#include "config.h"
#include "PortableShared/allocator_traits.hpp"
#include <omp.h>
#include "OffloadUsage.hpp"


namespace simlib
{

template<typename T>
T* lookupDeviceAddress(T* host_base)
{
  T* device_address;
  #pragma omp target data use_device_ptr(host_base)
  { device_address = host_base; }
  return device_address;
}

template<typename T, class BackingAllocator = std::allocator<T>>
struct MappedAllocator : public BackingAllocator
{
  using value_type    = typename BackingAllocator::value_type;
  using size_type     = typename BackingAllocator::size_type;

  MappedAllocator() = default;
  MappedAllocator(const MappedAllocator&) : device_base_(nullptr) {}
  template<class U, class V>
  MappedAllocator(const MappedAllocator<U, V>&) : device_base_(nullptr)
  {}

  template<class U>
  struct rebind
  {
    using other = MappedAllocator<U, typename std::allocator_traits<BackingAllocator>::template rebind_alloc<U>>;
  };

  T* get_device_addr() { return device_base_; }

  const T* get_device_addr() const { return device_base_; }

  value_type* allocate(std::size_t n)
  {
    static_assert(std::is_same<T, value_type>::value, "MappedAllocator and BackingAllocator data types must agree!");
    value_type* pt = BackingAllocator::allocate(n);
    #pragma omp target enter data map(alloc:pt[0:n])
    device_base_ = lookupDeviceAddress(pt);
    offload_mem_usage.recordAllocation(n * sizeof(T));
    return pt;
  }

  void attachExternal(const MappedAllocator& from, std::ptrdiff_t element_offset)
  {
    device_base_ = const_cast<T*>(from.get_device_addr()) + element_offset;
  }

  void deallocate(value_type* pt, std::size_t n)
  {
    offload_mem_usage.recordRelease(n * sizeof(T));
    #pragma omp target exit data map(delete:pt[0:n])
    BackingAllocator::deallocate(pt, n);
  }

private:
  T* device_base_ = nullptr;
};

template<typename T, class BackingAllocator>
struct mc_allocator_traits<MappedAllocator<T, BackingAllocator>>
{
  static constexpr bool host_visible = true;
  static constexpr bool has_dual_copy      = true;

  static void attachExternal(const MappedAllocator<T, BackingAllocator>& from,
                              MappedAllocator<T, BackingAllocator>& to,
                              std::ptrdiff_t element_offset)
  {
    to.attachExternal(from, element_offset);
  }

  static void fill_n(T* ptr, size_t n, const T& value)
  {
    mc_allocator_traits<BackingAllocator>::fill_n(ptr, n, value);
  }

  static void syncToDevice(MappedAllocator<T, BackingAllocator>& alloc, T* host_base, size_t n, size_t offset = 0)
  {
    #pragma omp target update to(host_base[offset:n])
    ;
  }

  static void syncFromDevice(MappedAllocator<T, BackingAllocator>& alloc, T* host_base, size_t n, size_t offset = 0)
  {
    #pragma omp target update from(host_base[offset:n])
    ;
  }

  static void intraDeviceCopyN(MappedAllocator<T, BackingAllocator>& alloc, size_t to, size_t n, size_t from)
  {
    auto* dev_data = alloc.get_device_addr();
    #pragma omp target teams distribute parallel for is_device_ptr(dev_data)
    for (int i = 0; i < n; i++)
      dev_data[to + i] = dev_data[from + i];
  }
};

template<typename T>
class DeviceBufferAllocator
{
public:
  using value_type    = T;
  using size_type     = size_t;

  DeviceBufferAllocator() = default;
  template<class U>
  DeviceBufferAllocator(const DeviceBufferAllocator<U>&)
  {}

  template<class U>
  struct rebind
  {
    using other = DeviceBufferAllocator<U>;
  };

  T* allocate(std::size_t n)
  {
    void* pt = omp_target_alloc(n * sizeof(T), omp_get_default_device());
    if (!pt)
      throw std::runtime_error("Allocation failed in DeviceBufferAllocator!");
    offload_mem_usage.recordAllocation(n * sizeof(T));
    return static_cast<T*>(pt);
  }

  void deallocate(T* p, std::size_t n)
  {
    omp_target_free(p, omp_get_default_device());
    offload_mem_usage.recordRelease(n * sizeof(T));
  }

  template<class U, class... Args>
  static void construct(U* p, Args&&... args)
  {}

  template<class U>
  static void destroy(U* p)
  {}
};

template<class T1, class T2>
bool operator==(const DeviceBufferAllocator<T1>&, const DeviceBufferAllocator<T2>&)
{
  return true;
}
template<class T1, class T2>
bool operator!=(const DeviceBufferAllocator<T1>&, const DeviceBufferAllocator<T2>&)
{
  return false;
}

template<typename T>
struct mc_allocator_traits<simlib::DeviceBufferAllocator<T>>
{
  static const bool host_visible = false;
  static const bool has_dual_copy      = false;
  static void fill_n(T* ptr, size_t n, const T& value) {}
};

}
#endif
