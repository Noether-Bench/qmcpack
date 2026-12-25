

#ifndef SIMLIB_H5IO_ARRAY_CONTAINERS_H
#define SIMLIB_H5IO_ARRAY_CONTAINERS_H

#include "container_access_core.h"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "CoreContainers/CoreArray.h"
#include "h5io_shape_traits.h"
#include "h5io_data_adapter.h"

namespace simlib
{
template<typename T>
struct hdf_value_proxy<Vector<T>> : public h5io_shape_info<T, 1>
{
  using FileShape = h5io_shape_info<T, 1>;
  using FileShape::dims;
  using FileShape::raw_address_of;
  using sample_array = Vector<T>;

  inline hdf_value_proxy(const sample_array& a) { dims[0] = a.size(); }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    if (!shapeAgrees<T>(grp, attribute_name, FileShape::rank, dims))
      ref.resize(dims[0]);
    return dataset_read(grp, attribute_name, raw_address_of(ref.data()), transfer_props);
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(ref.data()), transfer_props);
  }

  inline bool append(const sample_array& ref,
                     hid_t grp,
                     const std::string& attribute_name,
                     hsize_t& next_row_index,
                     hid_t transfer_props = H5P_DEFAULT)
  {
    constexpr hsize_t rank = FileShape::rank + 1;
    std::array<hsize_t, FileShape::rank + 1> row_dims;
    row_dims[0]    = 1;
    int axis_slot = 1;
    for (auto dim : dims)
    {
      row_dims[axis_slot] = dim;
      ++axis_slot;
    }
    return dataset_append(grp, attribute_name.c_str(), next_row_index, rank, row_dims.data(), raw_address_of(ref.data()), 1,
                      transfer_props);
  }
};


template<typename T>
struct hdf_value_proxy<Table2D<T>> : public h5io_shape_info<T, 2>
{
  using FileShape = h5io_shape_info<T, 2>;
  using FileShape::dims;
  using FileShape::raw_address_of;
  using sample_array = Table2D<T>;

  inline hdf_value_proxy(const sample_array& a)
  {
    dims[0] = a.rows();
    dims[1] = a.cols();
  }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    if (!shapeAgrees<T>(grp, attribute_name, FileShape::rank, dims))
      ref.resize(dims[0], dims[1]);
    return dataset_read(grp, attribute_name, raw_address_of(ref.data()), transfer_props);
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(ref.data()), transfer_props);
  }
};


template<typename T, unsigned D>
struct hdf_value_proxy<NdArray<T, D>> : public h5io_shape_info<T, D>
{
  using FileShape = h5io_shape_info<T, D>;
  using FileShape::dims;
  using FileShape::raw_address_of;
  using sample_array = NdArray<T, D>;

  inline hdf_value_proxy(const sample_array& a)
  {
    for (int i = 0; i < D; ++i)
      dims[i] = a.size(i);
  }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    if (!shapeAgrees<T>(grp, attribute_name, FileShape::rank, dims))
    {
      std::array<size_t, D> extent_array;
      std::copy(std::cbegin(dims), std::cend(dims), extent_array.begin());
      ref.resize(extent_array);
    }
    return dataset_read(grp, attribute_name, raw_address_of(ref.data()), transfer_props);
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(ref.data()), transfer_props);
  }
};

}
#endif
