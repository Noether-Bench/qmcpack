

#ifndef CORE_EXPR_NDARRAY_H
#define CORE_EXPR_NDARRAY_H

#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <type_traits>
#include "CoreVector.h"

template<class T, unsigned D, typename MEMPOOL = std::allocator<T>>
class NdArray
{
public:
  using Elem_t      = T;
  using Collection_t = simlib::Vector<T, MEMPOOL>;
  using Self_t      = NdArray<T, D, MEMPOOL>;

  NdArray() { extents.fill(0); }

  NdArray(const NdArray& rhs)
  {
    resize(rhs.dataset_extent());
    std::copy(rhs.begin(), rhs.end(), X.begin());
  }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  NdArray(const std::array<INDEXTYPE, D>& dims)
  {
    resize(dims);
  }

  template<typename... Args>
  NdArray(Args... sizes)
  {
    resize(sizes...);
  }

  Self_t& operator=(const T& rhs)
  {
    std::fill(X.begin(), X.end(), rhs);
    return *this;
  }

  Self_t& operator=(const NdArray& rhs)
  {
    if (&rhs != this)
    {
      resize(rhs.dataset_extent());
      std::copy(rhs.begin(), rhs.end(), X.begin());
    }
    return *this;
  }

  template<typename TT, typename DST_ALLOC>
  Self_t& operator=(const NdArray<TT, D, DST_ALLOC>& rhs)
  {
    resize(rhs.dataset_extent());
    std::copy(rhs.begin(), rhs.end(), X.begin());
    return *this;
  }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  void resize(const std::array<INDEXTYPE, D>& dims)
  {
    std::copy(dims.begin(), dims.end(), extents.begin());
    X.resize(product_of_dims(extents));
  }

  template<typename... Args>
  void resize(Args... sizes)
  {
    static_assert(sizeof...(Args) == D, "resize arguments must match dimensionality of NdArray");
    resize({static_cast<std::size_t>(std::forward<Args>(sizes))...});
  }

  inline unsigned dim() const { return D; }

  inline const std::array<size_t, D>& dataset_extent() const { return extents; }

  inline size_t size() const { return X.size(); }

  inline size_t size(int i) const { return extents[i]; }

  Collection_t& backingStore() { return X; }

  inline typename Collection_t::iterator begin() { return X.begin(); }

  inline typename Collection_t::iterator end() { return X.end(); }

  inline typename Collection_t::const_iterator begin() const { return X.begin(); }

  inline typename Collection_t::const_iterator end() const { return X.end(); }

  inline Elem_t* data() { return X.data(); }

  inline const Elem_t* data() const { return X.data(); }

  template<typename Allocator = MEMPOOL, typename = simlib::IsHybridSpace<Allocator>>
  inline Elem_t* offload_pointer()
  {
    return X.offload_pointer();
  }

  template<typename Allocator = MEMPOOL, typename = simlib::IsHybridSpace<Allocator>>
  inline const Elem_t* offload_pointer() const
  {
    return X.offload_pointer();
  }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  Elem_t* ptr_at(const std::array<INDEXTYPE, D>& multi_index)
  {
    return X.data() + linearIndex(multi_index);
  }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  const Elem_t* ptr_at(const std::array<INDEXTYPE, D>& multi_index) const
  {
    return X.data() + linearIndex(multi_index);
  }

  template<typename INDEXTYPE     = size_t,
           typename           = std::is_integral<INDEXTYPE>,
           typename Allocator = MEMPOOL,
           typename           = simlib::IsHybridSpace<Allocator>>
  Elem_t* device_ptr_at(const std::array<INDEXTYPE, D>& multi_index)
  {
    return X.offload_pointer() + linearIndex(multi_index);
  }

  template<typename INDEXTYPE     = size_t,
           typename           = std::is_integral<INDEXTYPE>,
           typename Allocator = MEMPOOL,
           typename           = simlib::IsHybridSpace<Allocator>>
  const Elem_t* device_ptr_at(const std::array<INDEXTYPE, D>& multi_index) const
  {
    return X.offload_pointer() + linearIndex(multi_index);
  }

  template<typename... Args>
  Elem_t* ptr_at(Args... multi_index)
  {
    static_assert(sizeof...(Args) == D, "data arguments must match dimensionality of NdArray");
    return ptr_at({static_cast<std::size_t>(std::forward<Args>(multi_index))...});
  }

  template<typename... Args>
  const Elem_t* ptr_at(Args... multi_index) const
  {
    static_assert(sizeof...(Args) == D, "data arguments must match dimensionality of NdArray");
    return ptr_at({static_cast<std::size_t>(std::forward<Args>(multi_index))...});
  }

  template<typename... Args, typename Allocator = MEMPOOL, typename = simlib::IsHybridSpace<Allocator>>
  Elem_t* device_ptr_at(Args... multi_index)
  {
    static_assert(sizeof...(Args) == D, "offload_pointer arguments must match dimensionality of NdArray");
    return device_ptr_at({static_cast<std::size_t>(std::forward<Args>(multi_index))...});
  }

  template<typename... Args, typename Allocator = MEMPOOL, typename = simlib::IsHybridSpace<Allocator>>
  const Elem_t* device_ptr_at(Args... multi_index) const
  {
    static_assert(sizeof...(Args) == D, "offload_pointer arguments must match dimensionality of NdArray");
    return device_ptr_at({static_cast<std::size_t>(std::forward<Args>(multi_index))...});
  }

  inline const Elem_t* head_ptr() const { return X.data(); }

  inline const Elem_t* tail_ptr() const { return X.data() + X.size(); }

  inline Elem_t* head_ptr() { return X.data(); }

  inline Elem_t* tail_ptr() { return X.data() + X.size(); }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  Elem_t& operator()(const std::array<INDEXTYPE, D>& multi_index)
  {
    return X[linearIndex(multi_index)];
  }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  const Elem_t& operator()(const std::array<INDEXTYPE, D>& multi_index) const
  {
    return X[linearIndex(multi_index)];
  }

  template<typename... Args>
  Elem_t& operator()(Args... multi_index)
  {
    static_assert(sizeof...(Args) == D, "operator() arguments must match dimensionality of NdArray");
    return operator()({static_cast<std::size_t>(std::forward<Args>(multi_index))...});
  }

  template<typename... Args>
  const Elem_t& operator()(Args... multi_index) const
  {
    static_assert(sizeof...(Args) == D, "operator() arguments must match dimensionality of NdArray");
    return operator()({static_cast<std::size_t>(std::forward<Args>(multi_index))...});
  }

  inline Elem_t sum() const
  {
    Elem_t s = 0;
    for (size_t i = 0; i < X.size(); ++i)
      s += X[i];
    return s;
  }

  template<typename Allocator = MEMPOOL, typename = simlib::IsHybridSpace<Allocator>>
  void syncToDevice(size_t size = 0, std::ptrdiff_t offset = 0)
  {
    X.syncToDevice(size, offset);
  }

  template<typename Allocator = MEMPOOL, typename = simlib::IsHybridSpace<Allocator>>
  void syncFromDevice(size_t size = 0, std::ptrdiff_t offset = 0)
  {
    X.syncFromDevice(size, offset);
  }

private:
  std::array<size_t, D> extents;
  Collection_t X;
  size_t product_of_dims(const std::array<size_t, D>& dims) const
  {
    return std::accumulate(dims.begin() + 1, dims.end(), dims[0], std::multiplies<size_t>());
  }

  template<typename INDEXTYPE = size_t, typename = std::is_integral<INDEXTYPE>>
  INDEXTYPE linearIndex(const std::array<INDEXTYPE, D>& multi_index) const
  {
    INDEXTYPE offset = multi_index[0];
    for (size_t i = 1; i < multi_index.size(); i++)
      offset = offset * extents[i] + multi_index[i];
    return offset;
  }
};

template<class T, unsigned D, class MemPolicy>
bool operator==(const NdArray<T, D, MemPolicy>& lhs, const NdArray<T, D, MemPolicy>& rhs)
{
  static_assert(simlib::mc_allocator_traits<MemPolicy>::host_visible,
                "operator== requires host accessible Vector.");
  if (lhs.size() == rhs.size())
  {
    for (size_t i = 0; i < rhs.size(); i++)
      if (lhs(i) != rhs(i))
        return false;
    return true;
  }
  else
    return false;
}

template<class T, unsigned D, class MemPolicy>
bool operator!=(const NdArray<T, D, MemPolicy>& lhs, const NdArray<T, D, MemPolicy>& rhs)
{
  static_assert(simlib::mc_allocator_traits<MemPolicy>::host_visible,
                "operator== requires host accessible Vector.");
  return !(lhs == rhs);
}
#endif
