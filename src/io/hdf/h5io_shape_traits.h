

#ifndef SIMLIB_H5IO_SHAPE_TRAITS_H
#define SIMLIB_H5IO_SHAPE_TRAITS_H


#include <complex>
#include <array>
#include "h5io_type_map.h"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"

namespace simlib
{
template<typename T, hsize_t NDIMS>
struct h5io_shape_info
{
  hsize_t dims[NDIMS > 0 ? NDIMS : 1];
  static constexpr hsize_t rank = NDIMS;
  static constexpr int extra_rank() { return 0; }
  inline static auto raw_address_of(T* a) { return a; }
  inline static auto raw_address_of(const T* a) { return a; }
};

template<typename T, hsize_t NDIMS>
struct h5io_shape_info<std::complex<T>, NDIMS> : public h5io_shape_info<T, NDIMS + 1>
{
  using ParentTable = h5io_shape_info<T, NDIMS + 1>;
  using ParentTable::dims;
  using ParentTable::rank;
  static constexpr int extra_rank() { return ParentTable::extra_rank() + 1; }
  inline h5io_shape_info() { dims[NDIMS] = 2; }
  inline static auto raw_address_of(std::complex<T>* a) { return ParentTable::raw_address_of(reinterpret_cast<T*>(a)); }
  inline static auto raw_address_of(const std::complex<T>* a) { return ParentTable::raw_address_of(reinterpret_cast<const T*>(a)); }
};

template<typename T, std::size_t D, hsize_t NDIMS>
struct h5io_shape_info<std::array<T, D>, NDIMS> : public h5io_shape_info<T, NDIMS + 1>
{
  using ParentTable = h5io_shape_info<T, NDIMS + 1>;
  using ParentTable::dims;
  using ParentTable::rank;
  inline h5io_shape_info() { dims[NDIMS] = D; }
  static constexpr int extra_rank() { return ParentTable::extra_rank() + 1; }
  inline static auto raw_address_of(std::array<T, D>* a) { return ParentTable::raw_address_of(a->data()); }
  inline static auto raw_address_of(const std::array<T, D>* a) { return ParentTable::raw_address_of(a->data()); }
};

template<typename T, unsigned D, hsize_t NDIMS>
struct h5io_shape_info<FixedVector<T, D>, NDIMS> : public h5io_shape_info<T, NDIMS + 1>
{
  using ParentTable = h5io_shape_info<T, NDIMS + 1>;
  using ParentTable::dims;
  using ParentTable::rank;
  inline h5io_shape_info() { dims[NDIMS] = D; }
  static constexpr int extra_rank() { return ParentTable::extra_rank() + 1; }
  inline static auto raw_address_of(FixedVector<T, D>* a) { return ParentTable::raw_address_of(a->data()); }
  inline static auto raw_address_of(const FixedVector<T, D>* a) { return ParentTable::raw_address_of(a->data()); }
};

template<typename T, unsigned D, hsize_t NDIMS>
struct h5io_shape_info<FullTensor<T, D>, NDIMS> : public h5io_shape_info<T, NDIMS + 2>
{
  using ParentTable = h5io_shape_info<T, NDIMS + 2>;
  using ParentTable::dims;
  using ParentTable::rank;
  inline h5io_shape_info()
  {
    dims[NDIMS]     = D;
    dims[NDIMS + 1] = D;
  }
  static constexpr int extra_rank() { return ParentTable::extra_rank() + 2; }
  inline static auto raw_address_of(FullTensor<T, D>* a) { return ParentTable::raw_address_of(a->data()); }
  inline static auto raw_address_of(const FullTensor<T, D>* a) { return ParentTable::raw_address_of(a->data()); }
};

}
#endif
