

#ifndef SIMLIB_H5IO_STD_CONTAINERS_H
#define SIMLIB_H5IO_STD_CONTAINERS_H

#include <vector>
#include <sstream>
#include <bitset>

namespace simlib
{
template<typename T>
struct hdf_value_proxy<std::vector<T>> : public h5io_shape_info<T, 1>
{
  using FileShape = h5io_shape_info<T, 1>;
  using FileShape::dims;
  using FileShape::raw_address_of;
  using sample_array = std::vector<T>;

  inline hdf_value_proxy(const sample_array& a) { dims[0] = a.size(); }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    if (!shapeAgrees<T>(grp, attribute_name, FileShape::rank, dims))
      ref.resize(dims[0]);
    return dataset_read(grp, attribute_name, raw_address_of(ref.data()), transfer_props);
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  { return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(ref.data()), transfer_props); }

  inline bool write(const sample_array& ref,
                    hid_t grp,
                    const std::string& attribute_name,
                    const std::vector<hsize_t>& dim_vector,
                    hid_t transfer_props) const
  { return dataset_write(grp, attribute_name.c_str(), dim_vector.size(), dim_vector.data(), raw_address_of(ref.data()), transfer_props); }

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

template<>
struct hdf_value_proxy<std::vector<bool>> : public h5io_shape_info<char, 1>
{
  using FileShape = h5io_shape_info<char, 1>;
  using FileShape::dims;
  using FileShape::raw_address_of;
  using sample_array = std::vector<bool>;

  inline hdf_value_proxy(const sample_array& a) { dims[0] = a.size(); }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    std::vector<char> byte_scratch;
    if (!shapeAgrees<char>(grp, attribute_name, FileShape::rank, dims))
      byte_scratch.resize(dims[0]);
    dataset_read(grp, attribute_name, raw_address_of(byte_scratch.data()), transfer_props);
    ref.resize(dims[0]);
    std::transform(byte_scratch.begin(), byte_scratch.end(), ref.begin(), [](auto& constantPart) { return constantPart > 0; });
    return true;
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    std::vector<char> byte_scratch(ref.size());
    std::transform(ref.begin(), ref.end(), byte_scratch.begin(), [](bool second_out) { return second_out ? 1 : 0; });
    return dataset_write(grp, attribute_name.c_str(), FileShape::rank, dims, raw_address_of(byte_scratch.data()), transfer_props);
  }

  inline bool write(const sample_array& ref,
                    hid_t grp,
                    const std::string& attribute_name,
                    const std::vector<hsize_t>& dim_vector,
                    hid_t transfer_props) const
  {
    std::vector<char> byte_scratch(ref.size());
    std::transform(ref.begin(), ref.end(), byte_scratch.begin(), [](bool second_out) { return second_out ? 1 : 0; });
    return dataset_write(grp, attribute_name.c_str(), dim_vector.size(), dim_vector.data(), raw_address_of(byte_scratch.data()), transfer_props);
  }
};

template<std::size_t N>
struct hdf_value_proxy<std::bitset<N>>
{
  using sample_array = std::bitset<N>;

  hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    unsigned long c = ref.to_ulong();
    hdf_value_proxy<unsigned long> hc(c);
    if (hc.read(ref, grp, attribute_name, transfer_props))
    {
      ref = c;
      return true;
    }
    else
      return false;
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    unsigned long c = ref.to_ulong();
    hdf_value_proxy<unsigned long> hc(c);
    return hc.write(ref, grp, attribute_name, transfer_props);
  }
};


template<>
struct hdf_value_proxy<std::string>
{
  using sample_array = std::string;

  hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    hid_t dataset = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
    if (dataset < 0)
      return false;
    hid_t elem_type = H5Dget_type(dataset);
    if (elem_type < 0)
    {
      H5Dclose(dataset);
      return false;
    }
    hid_t space_handle = H5Dget_space(dataset);
    if (space_handle < 0)
    {
      H5Tclose(elem_type);
      H5Dclose(dataset);
      return false;
    }

    const hssize_t stored_count = H5Sget_simple_extent_npoints(space_handle);
    H5Sclose(space_handle);

    hsize_t size = 0;
    if (stored_count > 0 && H5Tequal(elem_type, H5T_NATIVE_CHAR) > 0)
      size = stored_count;
    else if (stored_count == 1 && H5Tget_class(elem_type) == H5T_STRING && H5Tis_variable_str(elem_type) == 0)
      size = H5Tget_size(elem_type);

    if (size == 0 || size > ref.max_size())
    {
      H5Tclose(elem_type);
      H5Dclose(dataset);
      return false;
    }
    ref.resize(size);
    herr_t ret = H5Dread(dataset, elem_type, H5S_ALL, H5S_ALL, transfer_props, ref.data());
    H5Tclose(elem_type);
    H5Dclose(dataset);
    return ret >= 0;
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    hid_t fixed_str_type = H5Tcopy(H5T_C_S1);
    if (fixed_str_type < 0)
      return false;
    if (H5Tset_size(fixed_str_type, ref.size()) < 0)
    {
      H5Tclose(fixed_str_type);
      return false;
    }
    hsize_t dim = 1;

    herr_t ret = -1;
    hid_t h1   = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
    if (h1 < 0)
    {
      hid_t space_handle = H5Screate_simple(1, &dim, NULL);
      if (space_handle < 0)
      {
        H5Tclose(fixed_str_type);
        return false;
      }
      hid_t dataset = H5Dcreate(grp, attribute_name.c_str(), fixed_str_type, space_handle, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      if (dataset < 0)
      {
        H5Sclose(space_handle);
        H5Tclose(fixed_str_type);
        return false;
      }
      ret = H5Dwrite(dataset, fixed_str_type, H5S_ALL, H5S_ALL, transfer_props, ref.data());
      H5Sclose(space_handle);
      H5Dclose(dataset);
    }
    else
    {
      ret = H5Dwrite(h1, fixed_str_type, H5S_ALL, H5S_ALL, transfer_props, ref.data());
      H5Dclose(h1);
    }
    H5Tclose(fixed_str_type);
    return ret >= 0;
  }
};

template<>
struct hdf_value_proxy<std::vector<std::string>>
{
  using sample_array = std::vector<std::string>;

  hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    hid_t elem_type = H5Tcopy(H5T_C_S1);
    if (elem_type < 0)
      return false;
    if (H5Tset_size(elem_type, H5T_VARIABLE) < 0)
    {
      H5Tclose(elem_type);
      return false;
    }
    hid_t dataset = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
    std::vector<char*> name_pointers;
    herr_t ret = -1;
    if (dataset >= 0)
    {
      hsize_t dim_extent = 0;
      hid_t space_handle = H5Dget_space(dataset);
      if (space_handle < 0)
      {
        H5Dclose(dataset);
        H5Tclose(elem_type);
        return false;
      }
      if (H5Sget_simple_extent_ndims(space_handle) != 1 || H5Sget_simple_extent_dims(space_handle, &dim_extent, nullptr) != 1 ||
          dim_extent > name_pointers.max_size())
      {
        H5Sclose(space_handle);
        H5Dclose(dataset);
        H5Tclose(elem_type);
        return false;
      }

      if (dim_extent == 0)
      {
        H5Sclose(space_handle);
        H5Dclose(dataset);
        H5Tclose(elem_type);
        return true;
      }

      name_pointers.resize(dim_extent);
      ret = H5Dread(dataset, elem_type, H5S_ALL, H5S_ALL, transfer_props, name_pointers.data());

      if (ret >= 0)
      {
        for (std::size_t i = 0; i < dim_extent; i++)
          ref.push_back(name_pointers[i]);
      }

      if (H5Dvlen_reclaim(elem_type, space_handle, transfer_props, name_pointers.data()) < 0)
        ret = -1;

      H5Sclose(space_handle);
      H5Dclose(dataset);
    }
    H5Tclose(elem_type);

    return ret >= 0;
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    hid_t elem_type = H5Tcopy(H5T_C_S1);
    if (elem_type < 0)
      return false;
    if (H5Tset_size(elem_type, H5T_VARIABLE) < 0)
    {
      H5Tclose(elem_type);
      return false;
    }
    hsize_t dim = ref.size();

    std::vector<const char*> name_pointers;
    for (std::size_t i = 0; i < ref.size(); i++)
      name_pointers.push_back(ref[i].data());

    hid_t h1   = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
    herr_t ret = -1;
    if (h1 < 0)
    {
      hid_t space_handle = H5Screate_simple(1, &dim, NULL);
      if (space_handle < 0)
      {
        H5Tclose(elem_type);
        return false;
      }
      hid_t dataset = H5Dcreate(grp, attribute_name.c_str(), elem_type, space_handle, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      if (dataset < 0)
      {
        H5Sclose(space_handle);
        H5Tclose(elem_type);
        return false;
      }
      ret = H5Dwrite(dataset, elem_type, H5S_ALL, H5S_ALL, transfer_props, name_pointers.data());
      H5Sclose(space_handle);
      H5Dclose(dataset);
    }
    else
    {
      ret = H5Dwrite(h1, elem_type, H5S_ALL, H5S_ALL, transfer_props, name_pointers.data());
      H5Dclose(h1);
    }

    H5Tclose(elem_type);
    return ret >= 0;
  }
};

template<>
struct hdf_value_proxy<std::ostringstream>
{
  using sample_array = std::ostringstream;

  hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, char* name, hid_t transfer_props = H5P_DEFAULT) { return false; }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    std::string clone(ref.str());
    hdf_value_proxy<std::string> string_adapter(clone);
    return string_adapter.write(clone, grp, attribute_name);
  }
};

}
#endif
