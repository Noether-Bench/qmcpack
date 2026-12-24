#ifndef SIMLIB_ACCELMEMORY_GPU_H
#define SIMLIB_ACCELMEMORY_GPU_H

#include <cstdlib>
#include <stdexcept>
#include "PortableShared/UsageLedger.hpp"
#include "PortableShared/AccelMemory.hpp"
#include "PortableShared/allocator_traits.hpp"
#include "ExecStreamGpu.hpp"
#include "DeviceRuntime.hpp"
#include "GpuFill.hpp"

namespace simlib
{

namespace accel_ops
{

template<>
class AccelMemory<BackendKind::CUDA>
{
public:
  static UsageLedger dev_mem_ledger_;

  static size_t deviceBytesInUse() { return dev_mem_ledger_.bytesInUse(); }

  static size_t queryDeviceFree()
  {
    size_t free, total;
    gpuErrorCheck(cudaMemGetInfo(&free, &total), "cudaMemGetInfo failed!");
    return free;
  }

  static void selectDevice(int target_device)
  {
    int cur_device = -1;
    gpuErrorCheck(cudaGetDevice(&cur_device), "cudaGetDevice failed!");
    if (cur_device != target_device)
      gpuErrorCheck(cudaSetDevice(target_device), "cudaSetDevice failed!");
  }

  static void acquireDevice(void** ptr, size_t size) { gpuErrorCheck(cudaMalloc(ptr, size), "cudaMalloc failed!"); }

  static void releaseDevice(void* ptr) { gpuErrorCheck(cudaFree(ptr), "cudaFree failed!"); }

  static void acquireHost(void** ptr, size_t size)
  {
    gpuErrorCheck(cudaMallocHost(ptr, size), "cudaMallocHost failed!");
  }

  static void releaseHost(void* ptr) { gpuErrorCheck(cudaFreeHost(ptr), "cudaFreeHost failed!"); }

  static void pinHost(void* ptr, size_t size)
  {
    gpuErrorCheck(cudaHostRegister(ptr, size, cudaHostRegisterDefault), "cudaHostRegister failed!");
  }

  static void unpinHost(void* ptr) { gpuErrorCheck(cudaHostUnregister(ptr), "cudaHostUnregister failed!"); }

  static void memcpy(void* dst, const void* src, size_t size)
  {
    gpuErrorCheck(cudaMemcpy(dst, src, size, cudaMemcpyDefault), "cudaMemcpy failed");
  }

  template<typename T>
  using DevMemAllocator = DeviceBufferImpl<T, BackendKind::CUDA>;

  template<typename T>
  using BackingAllocator = HostBufferImpl<T, BackendKind::CUDA>;

  template<typename T, class BASE_ALLOC = std::allocator<T>>
  using PinnedBufAllocator = PinnedBufferImpl<T, BackendKind::CUDA, BASE_ALLOC>;
};

extern template class AccelMemory<BackendKind::CUDA>;

}

template<typename T>
struct GpuManagedAllocator
{
  using value_type    = T;
  using size_type     = size_t;

  GpuManagedAllocator() = default;
  template<class U>
  GpuManagedAllocator(const GpuManagedAllocator<U>&)
  {}

  template<class U>
  struct rebind
  {
    using other = GpuManagedAllocator<U>;
  };

  T* allocate(std::size_t n)
  {
    void* pt;
    gpuErrorCheck(cudaMallocManaged(&pt, n * sizeof(T)), "Allocation failed in GpuManagedAllocator!");
    if ((size_t(pt)) & (MC_SIMD_ALIGNMENT - 1))
      throw std::runtime_error("Unaligned memory allocated in GpuManagedAllocator");
    return static_cast<T*>(pt);
  }
  void deallocate(T* p, std::size_t) { gpuErrorCheck(cudaFree(p), "Deallocation failed in GpuManagedAllocator!"); }
};

template<class T>
using GpuAllocator = accel_ops::AccelMemory<BackendKind::CUDA>::DevMemAllocator<T>;

template<typename T>
struct mc_allocator_traits<simlib::GpuAllocator<T>>
{
  static const bool host_visible = false;
  static const bool has_dual_copy      = false;
  static void fill_n(T* ptr, size_t n, const T& value) { simlib::gpu_fill_n(ptr, n, value); }
};

template<typename T>
using GpuHostAllocator = accel_ops::AccelMemory<BackendKind::CUDA>::BackingAllocator<T>;

template<typename T, class BASE_ALLOC = std::allocator<T>>
using GpuLockedPageAllocator = accel_ops::AccelMemory<BackendKind::CUDA>::PinnedBufAllocator<T, BASE_ALLOC>;

}

#endif
