

#ifndef SIMLIB_H5IO_DATA_ADAPTER_H
#define SIMLIB_H5IO_DATA_ADAPTER_H

#include "h5io_raw_api.h"
#include "h5io_shape_traits.h"
#include "container_access.h"

namespace simlib
{

template<typename T>
struct hdf_value_proxy : public h5io_shape_info<T, 0>
{
  using sample_array = T;
  using FileShape = h5io_shape_info<T, 0>;
  using FileShape::dims;
  using FileShape::raw_address_of;

  inline hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    return dataset_read(grp, attribute_name, raw_address_of(&ref), transfer_props);
  }

  inline bool probe_presence(hid_t grp, const std::string& attribute_name) { return dataset_exists(grp, attribute_name); }

  inline bool probe_stored_type(hid_t grp, const std::string& attribute_name) { return dataset_type_matches<sample_array>(grp, attribute_name); }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(&ref), transfer_props);
  }

  inline bool append(const sample_array& ref,
                     hid_t grp,
                     const std::string& attribute_name,
                     hsize_t& leading_write_pos,
                     hid_t transfer_props = H5P_DEFAULT) const
  {
    constexpr hsize_t rank = FileShape::rank + 1;
    std::array<hsize_t, rank> row_dims;
    row_dims[0] = 1;
    std::copy(dims.begin(), dims.end(), row_dims.begin() + 1);
    return dataset_append(grp, attribute_name.c_str(), leading_write_pos, rank, row_dims.data(), raw_address_of(&ref), 1,
                      transfer_props);
  }
};

template<>
struct hdf_value_proxy<bool> : public h5io_shape_info<int, 0>
{
  using sample_array = bool;
  using FileShape = h5io_shape_info<int, 0>;
  using FileShape::dims;
  using FileShape::raw_address_of;

  inline hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    int copy  = static_cast<int>(ref);
    bool is_successful = dataset_read(grp, attribute_name, raw_address_of(&copy), transfer_props);
    ref       = static_cast<bool>(copy);
    return is_successful;
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    int copy = static_cast<int>(ref);
    return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(&copy), transfer_props);
  }
};

}
#endif
