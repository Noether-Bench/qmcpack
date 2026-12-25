#ifndef SIMLIB_SOA_STORAGE_H
#define SIMLIB_SOA_STORAGE_H

#include <type_traits>
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/CoreVector.h"
#include "CoreSoA/LayoutConverter.h"

namespace simlib
{
template<typename T, unsigned D, typename MemPolicy = simd_default_allocator<T>>
struct SoaStorage
{
  using ElementTuple_t = FixedVector<T, D>;
  using size_type    = size_t;
  using value_type   = T;

  SoaStorage() : numUsed(0), paddedExtent(0), numReserved(0), dataStart(nullptr) {}

  SoaStorage(T* ptr, size_type n, size_type padded_row_length) : numUsed(n), paddedExtent(padded_row_length), numReserved(0), dataStart(ptr) {}

  ~SoaStorage() { free(); }

  SoaStorage(const SoaStorage& in) : numUsed(0), paddedExtent(0), numReserved(0), dataStart(nullptr)
  {
    resize(in.numUsed);
    std::copy_n(in.dataStart, paddedExtent * D, dataStart);
  }

  SoaStorage& operator=(const SoaStorage& in)
  {
    if (dataStart != in.dataStart)
    {
      if (numUsed != in.numUsed)
        resize(in.numUsed);
      std::copy_n(in.dataStart, paddedExtent * D, dataStart);
    }
    return *this;
  }

  SoaStorage(SoaStorage&& in) noexcept
      : numUsed(in.numUsed), paddedExtent(in.paddedExtent), numReserved(in.numReserved), dataStart(std::move(in.dataStart))
  {
    in.dataStart     = nullptr;
    in.numReserved = 0;
    in.numUsed     = 0;
    in.paddedExtent    = 0;
  }

  explicit SoaStorage(size_type n) : numUsed(0), paddedExtent(0), numReserved(0), dataStart(nullptr) { resize(n); }

  template<typename T1>
  SoaStorage(const Vector<FixedVector<T1, D>>& in) : numUsed(0), paddedExtent(0), numReserved(0), dataStart(nullptr)
  {
    resize(in.size());
    fillFromAos(in);
  }

  template<typename T1>
  SoaStorage& operator=(const Vector<FixedVector<T1, D>>& in)
  {
    resize(in.size());
    fillFromAos(in);
    return *this;
  }

  template<typename T1>
  SoaStorage& operator=(const T1 in)
  {
    std::fill(dataStart, dataStart + paddedExtent * D, static_cast<T>(in));
    return *this;
  }

  inline void resize(size_type n)
  {
    static_assert(std::is_same<T, typename MemPolicy::value_type>::value,
                  "SoaStorage and MemPolicy data types must agree!");
    if (usesExternalMemory())
      throw std::runtime_error("Resize not permitted on SoaStorage constructed by initialized memory.");

    size_type padded_row_length = paddedElemCount<T, MemPolicy::alignment>(n);

    if (padded_row_length * D > numReserved)
    {
      if (numReserved)
        memPolicy.deallocate(dataStart, numReserved);
      numUsed     = n;
      paddedExtent    = padded_row_length;
      numReserved = paddedExtent * D;
      dataStart     = memPolicy.allocate(numReserved);
    }
    else
    {
      numUsed  = n;
      paddedExtent = padded_row_length;
    }
  }

  inline void clear()
  {
    numUsed  = 0;
    paddedExtent = 0;
  }

  inline void attachExternal(size_type n, size_type padded_row_length, T* ptr)
  {
    if (numReserved)
    {
      free();
    }
    numUsed  = n;
    paddedExtent = padded_row_length;
    dataStart  = ptr;
  }

  template<typename COLLECTION>
  void attachExternal(size_type n, size_type padded_row_length, const COLLECTION& other, T* ptr)
  {
    if (numReserved)
    {
      free();
    }
    numUsed  = n;
    paddedExtent = padded_row_length;
    dataStart  = ptr;
    mc_allocator_traits<MemPolicy>::attachExternal(other.memPolicy, memPolicy, other.data(), ptr);
  }

  inline bool isExternal() { return numUsed > 0 && numReserved == 0; }

  void extractToAos(Vector<FixedVector<T, D>>& out) const
  {
    LayoutConverter::SoaToAosLayout(dataStart, paddedExtent, numUsed, D, reinterpret_cast<T*>(out.head_ptr()), D);
  }

  inline void free()
  {
    if (numReserved)
      memPolicy.deallocate(dataStart, numReserved);
    numUsed     = 0;
    paddedExtent    = 0;
    numReserved = 0;
    dataStart     = nullptr;
  }

  inline size_type size() const { return numUsed; }

  inline size_type capacity() const { return paddedExtent; }

  void fillFromAos(const Vector<FixedVector<T, D>>& in)
  {
    LayoutConverter::AosToSoaLayout(reinterpret_cast<const T*>(in.head_ptr()), D, numUsed, D, dataStart, paddedExtent);
  }

  inline const ElementTuple_t operator[](size_type i) const { return ElementTuple_t(dataStart + i, paddedExtent); }

  struct ElementProxy
  {
    T* _base;
    size_type M;
    inline ElementProxy(T* a, size_type ng) : _base(a), M(ng) {}
    template<typename T1>
    inline ElementProxy& operator=(const FixedVector<T1, D>& rhs)
    {
#pragma unroll
      for (size_type i = 0; i < D; ++i)
        *(_base + M * i) = rhs[i];
      return *this;
    }

    template<typename T1>
    inline ElementProxy& operator=(const T1 rhs)
    {
#pragma unroll
      for (size_type i = 0; i < D; ++i)
        *(_base + M * i) = rhs;
      return *this;
    }
  };

  inline ElementProxy operator()(size_type i) { return ElementProxy(dataStart + i, paddedExtent); }
  inline T* data() { return dataStart; }
  inline const T* data() const { return dataStart; }
  T* mutableDataPtr() const { return dataStart; }
  inline T* restrict data(size_type i) { return dataStart + i * paddedExtent; }
  inline const T* restrict data(size_type i) const { return dataStart + i * paddedExtent; }
  inline T* end() { return dataStart + D * paddedExtent; }
  inline const T* end() const { return dataStart + D * paddedExtent; }


  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline T* offload_pointer()
  {
    return memPolicy.get_device_addr();
  }
  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline const T* offload_pointer() const
  {
    return memPolicy.get_device_addr();
  }
  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline T* restrict offload_pointer(size_type i)
  {
    return memPolicy.get_device_addr() + i * paddedExtent;
  }
  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline const T* restrict offload_pointer(size_type i) const
  {
    return memPolicy.get_device_addr() + i * paddedExtent;
  }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void syncToDevice()
  {
    mc_allocator_traits<MemPolicy>::syncToDevice(memPolicy, dataStart, paddedExtent * D);
  }
  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void syncFromDevice()
  {
    mc_allocator_traits<MemPolicy>::syncFromDevice(memPolicy, dataStart, paddedExtent * D);
  }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void deviceCopyComponent(unsigned to, unsigned from)
  {
    auto* host_base   = this->data();
    auto copy_source_index = this->data(from) - host_base;
    auto copy_target_index   = this->data(to) - host_base;
    auto item_count       = this->size();
    mc_allocator_traits<MemPolicy>::intraDeviceCopyN(memPolicy, copy_target_index, item_count, copy_source_index);
  }

private:
  size_type numUsed;
  size_type paddedExtent;
  size_type numReserved;
  T* dataStart;
  MemPolicy memPolicy;

  inline bool usesExternalMemory() const { return paddedExtent * D > numReserved; }

  friend class simlib::Vector<T, MemPolicy>;

  template<typename OtherElem, unsigned PeerDim, typename PeerAllocator>
  friend struct SoaStorage;
};

}

#endif
