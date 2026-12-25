

#ifndef SIMLIB_H5IO_RAW_API_H
#define SIMLIB_H5IO_RAW_API_H


#include <vector>
#include "h5io_type_map.h"
#include "h5io_shape_traits.h"

namespace simlib
{
template<typename T, typename IT>
inline bool probeDataExtent(hid_t grp, const std::string& attribute_name, std::vector<IT>& extent_out)
{
  using ElemShapeType = h5io_shape_info<T, 0>;
  ElemShapeType ElemLayout;

  hid_t h1 = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  if (h1 < 0)
    return false;
  hid_t space_handle = H5Dget_space(h1);
  if (space_handle < 0)
  {
    H5Dclose(h1);
    return false;
  }
  int rank = H5Sget_simple_extent_ndims(space_handle);

  bool result_ok = false;
  if (rank >= 0)
  {
    if (rank < ElemShapeType::rank)
    {
      H5Sclose(space_handle);
      H5Dclose(h1);
      throw std::runtime_error(attribute_name + " dataset is too small for the requested data type");
    }
    else
    {
      std::vector<hsize_t> stored_extent(rank);
      if (H5Sget_simple_extent_dims(space_handle, stored_extent.data(), NULL) < 0)
      {
        H5Sclose(space_handle);
        H5Dclose(h1);
        return false;
      }

      int caller_rank   = rank - ElemShapeType::extra_rank();
      bool extent_matches = true;
      for (int dim = caller_rank, stored_axis = 0; dim < rank; dim++, stored_axis++)
        if (stored_extent[dim] != ElemLayout.dims[stored_axis])
          extent_matches = false;
      if (!extent_matches)
      {
        H5Sclose(space_handle);
        H5Dclose(h1);
        throw std::runtime_error("The lower dimensions (container node type) of " + attribute_name +
                                 " dataset do not match the requested data type");
      }
      else
      {
        extent_out.resize(caller_rank);
        for (int dim = 0; dim < caller_rank; dim++)
          extent_out[dim] = static_cast<IT>(stored_extent[dim]);
        result_ok = true;
      }
    }
  }

  H5Sclose(space_handle);
  H5Dclose(h1);
  return result_ok;
}

template<typename T>
inline bool shapeAgrees(hid_t grp, const std::string& attribute_name, int rank, hsize_t* dims)
{
  using ElemShapeType = h5io_shape_info<T, 0>;

  std::vector<hsize_t> whole_extent_in;
  if (probeDataExtent<T>(grp, attribute_name, whole_extent_in))
  {
    const int caller_rank = rank - ElemShapeType::extra_rank();
    if (whole_extent_in.size() != caller_rank)
      throw std::runtime_error(attribute_name + " data space rank does not match\n");

    bool is_same = true;
    for (int i = 0; i < caller_rank; ++i)
    {
      is_same &= (whole_extent_in[i] == dims[i]);
      dims[i] = whole_extent_in[i];
    }
    return is_same;
  }
  else
    return false;
}

template<typename T>
inline bool dataset_read(hid_t grp, const std::string& attribute_name, T* first, hid_t transfer_props)
{
  if (grp < 0)
    return true;
  hid_t h1 = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  if (h1 < 0)
    return false;
  hid_t mem_type_handle = native_type_of(*first);
  herr_t ret        = H5Dread(h1, mem_type_handle, H5S_ALL, H5S_ALL, transfer_props, first);
  H5Dclose(h1);
  return ret != -1;
}

inline bool dataset_exists(hid_t grp, const std::string& attribute_name)
{
  if (grp < 0)
    return true;
  hid_t h1 = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  if (h1 < 0)
    return false;
  H5Dclose(h1);
  return true;
}

template<typename T>
inline bool dataset_type_matches(hid_t grp, const std::string& attribute_name)
{
  if (grp < 0)
    return true;
  hid_t h1 = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  if (h1 < 0)
    throw std::runtime_error(attribute_name + " dataset either does not exist or there was an error opening it.");
  T workspace_buf(0);
  hid_t mem_type_handle = native_type_of(workspace_buf);
  hid_t elem_type    = H5Dget_type(h1);
  if (elem_type < 0)
  {
    H5Dclose(h1);
    throw std::runtime_error(attribute_name + " dataset either does not exist or there was an error determining its type.");
  }
  htri_t type_equal_flag = H5Tequal(elem_type, mem_type_handle);
  H5Tclose(elem_type);
  H5Dclose(h1);
  switch (type_equal_flag)
  {
  case 1:
    return true;
  case 0:
    return false;
  default:
    throw std::runtime_error("Type comparison attempted with an invalid type or nonexistent dataset " + attribute_name);
  }
}

template<typename T>
inline bool dataset_write(hid_t grp,
                      const std::string& attribute_name,
                      hsize_t ndims,
                      const hsize_t* dims,
                      const T* first,
                      hid_t transfer_props)
{
  if (grp < 0)
    return true;
  hid_t mem_type_handle = native_type_of(*first);
  hid_t h1          = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  herr_t ret        = -1;
  if (h1 < 0)
  {
    hid_t space_handle = H5Screate_simple(ndims, dims, NULL);
    if (space_handle < 0)
      return false;
    hid_t dataset = H5Dcreate(grp, attribute_name.c_str(), mem_type_handle, space_handle, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dataset < 0)
    {
      H5Sclose(space_handle);
      return false;
    }
    ret = H5Dwrite(dataset, mem_type_handle, H5S_ALL, H5S_ALL, transfer_props, first);
    H5Sclose(space_handle);
    H5Dclose(dataset);
  }
  else
  {
    ret = H5Dwrite(h1, mem_type_handle, H5S_ALL, H5S_ALL, H5P_DEFAULT, first);
    H5Dclose(h1);
  }
  return ret >= 0;
}


template<typename T>
bool dataset_read(hid_t grp,
              const std::string& attribute_name,
              hsize_t ndims,
              const hsize_t* full_counts,
              const hsize_t* per_rank_sizes,
              const hsize_t* offsets,
              T* first,
              hid_t transfer_props)
{
  if (grp < 0)
    return true;
  hid_t h1 = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  if (h1 < 0)
    return false;

  hid_t space_handle = H5Dget_space(h1);
  if (space_handle < 0)
  {
    H5Dclose(h1);
    return false;
  }

  hid_t memspace = H5Screate_simple(ndims, per_rank_sizes, NULL);
  if (memspace < 0)
  {
    H5Sclose(space_handle);
    H5Dclose(h1);
    return false;
  }

  const std::vector<hsize_t> unit_strides(ndims, 1);
  herr_t ret = H5Sselect_hyperslab(space_handle, H5S_SELECT_SET, offsets, NULL, unit_strides.data(), per_rank_sizes);
  if (ret >= 0)
  {
    hid_t mem_type_handle = native_type_of(*first);
    ret               = H5Dread(h1, mem_type_handle, memspace, space_handle, transfer_props, first);
  }

  H5Sclose(space_handle);
  H5Sclose(memspace);
  H5Dclose(h1);
  return ret >= 0;
}


template<typename T>
inline bool dataset_write(hid_t grp,
                      const std::string& attribute_name,
                      hsize_t ndims,
                      const hsize_t* full_counts,
                      const hsize_t* per_rank_sizes,
                      const hsize_t* offsets,
                      const T* first,
                      hid_t transfer_props)
{
  if (grp < 0)
    return true;
  hid_t mem_type_handle = native_type_of(*first);
  hid_t h1          = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  herr_t ret        = -1;

  const std::vector<hsize_t> unit_strides(ndims, 1);
  if (h1 < 0)
  {
    hid_t space_handle = H5Screate_simple(ndims, full_counts, NULL);
    if (space_handle < 0)
      return false;
    hid_t dataset = H5Dcreate(grp, attribute_name.c_str(), mem_type_handle, space_handle, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dataset < 0)
    {
      H5Sclose(space_handle);
      return false;
    }

    hid_t disk_space_id = H5Dget_space(dataset);
    if (disk_space_id < 0)
    {
      H5Dclose(dataset);
      H5Sclose(space_handle);
      return false;
    }
    ret = H5Sselect_hyperslab(disk_space_id, H5S_SELECT_SET, offsets, NULL, unit_strides.data(), per_rank_sizes);
    if (ret >= 0)
    {
      hid_t memspace = H5Screate_simple(ndims, per_rank_sizes, NULL);
      if (memspace >= 0)
      {
        ret = H5Dwrite(dataset, mem_type_handle, memspace, disk_space_id, transfer_props, first);
        H5Dclose(memspace);
      }
      else
        ret = -1;
    }

    H5Sclose(disk_space_id);
    H5Dclose(dataset);
    H5Sclose(space_handle);
  }
  else
  {
    hid_t disk_space_id = H5Dget_space(h1);
    if (disk_space_id < 0)
    {
      H5Dclose(h1);
      return false;
    }
    ret = H5Sselect_hyperslab(disk_space_id, H5S_SELECT_SET, offsets, NULL, unit_strides.data(), per_rank_sizes);
    if (ret >= 0)
    {
      hid_t memspace = H5Screate_simple(ndims, per_rank_sizes, NULL);
      if (memspace >= 0)
      {
        ret = H5Dwrite(h1, mem_type_handle, memspace, disk_space_id, transfer_props, first);
        H5Dclose(memspace);
      }
      else
        ret = -1;
    }

    H5Sclose(disk_space_id);
    H5Dclose(h1);
  }
  return ret >= 0;
}

template<typename T>
bool dataset_read(hid_t grp,
              const std::string& attribute_name,
              hsize_t ndims,
              const hsize_t* full_counts,
              const hsize_t* per_rank_sizes,
              const hsize_t* offsets,
              hsize_t mem_rank,
              const hsize_t* mem_full_span,
              const hsize_t* mem_span,
              const hsize_t* mem_origin,
              T* first,
              hid_t transfer_props)
{
  if (grp < 0)
    return true;
  hid_t h1 = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  if (h1 < 0)
    return false;

  hid_t space_handle = H5Dget_space(h1);
  if (space_handle < 0)
  {
    H5Dclose(h1);
    return false;
  }
  if (ndims != H5Sget_simple_extent_ndims(space_handle))
  {
    H5Sclose(space_handle);
    H5Dclose(h1);
    throw std::runtime_error(attribute_name + " data space does not match ");
  }
  const std::vector<hsize_t> unit_strides(std::max(ndims, mem_rank), 1);
  herr_t ret = H5Sselect_hyperslab(space_handle, H5S_SELECT_SET, offsets, NULL, unit_strides.data(), per_rank_sizes);
  if (ret >= 0)
  {
    hid_t memspace = H5Screate_simple(mem_rank, mem_full_span, NULL);
    if (memspace < 0)
    {
      H5Sclose(space_handle);
      H5Dclose(h1);
      return false;
    }
    herr_t mem_status = H5Sselect_hyperslab(memspace, H5S_SELECT_SET, mem_origin, NULL, unit_strides.data(), mem_span);
    if (mem_status >= 0)
    {
      hid_t mem_type_handle = native_type_of(*first);
      ret               = H5Dread(h1, mem_type_handle, memspace, space_handle, transfer_props, first);
    }
    else
      ret = -1;
    H5Sclose(memspace);
  }

  H5Sclose(space_handle);
  H5Dclose(h1);
  return ret >= 0;
}

template<typename T>
inline bool dataset_write(hid_t grp,
                      const std::string& attribute_name,
                      hsize_t ndims,
                      const hsize_t* full_counts,
                      const hsize_t* per_rank_sizes,
                      const hsize_t* offsets,
                      hsize_t mem_rank,
                      const hsize_t* mem_full_span,
                      const hsize_t* mem_span,
                      const hsize_t* mem_origin,
                      const T* first,
                      hid_t transfer_props)
{
  if (grp < 0)
    return true;
  hid_t mem_type_handle = native_type_of(*first);
  hid_t h1          = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  herr_t ret        = -1;

  const std::vector<hsize_t> unit_strides(std::max(ndims, mem_rank), 1);
  if (h1 < 0)
  {
    hid_t space_handle = H5Screate_simple(ndims, full_counts, NULL);
    if (space_handle < 0)
      return false;
    hid_t dataset = H5Dcreate(grp, attribute_name.c_str(), mem_type_handle, space_handle, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dataset < 0)
    {
      H5Sclose(space_handle);
      return false;
    }

    hid_t disk_space_id = H5Dget_space(dataset);
    if (disk_space_id < 0)
    {
      H5Dclose(dataset);
      H5Sclose(space_handle);
      return false;
    }
    ret = H5Sselect_hyperslab(disk_space_id, H5S_SELECT_SET, offsets, NULL, unit_strides.data(), per_rank_sizes);
    if (ret >= 0)
    {
      hid_t memspace = H5Screate_simple(mem_rank, mem_full_span, NULL);
      if (memspace >= 0)
      {
        herr_t mem_status = H5Sselect_hyperslab(memspace, H5S_SELECT_SET, mem_origin, NULL, unit_strides.data(), mem_span);
        if (mem_status >= 0)
          ret = H5Dwrite(dataset, mem_type_handle, memspace, disk_space_id, transfer_props, first);
        else
          ret = -1;
        H5Dclose(memspace);
      }
      else
        ret = -1;
    }

    H5Sclose(disk_space_id);
    H5Dclose(dataset);
    H5Sclose(space_handle);
  }
  else
  {
    hid_t disk_space_id = H5Dget_space(h1);
    if (disk_space_id < 0)
    {
      H5Dclose(h1);
      return false;
    }
    ret = H5Sselect_hyperslab(disk_space_id, H5S_SELECT_SET, offsets, NULL, unit_strides.data(), per_rank_sizes);
    if (ret >= 0)
    {
      hid_t memspace = H5Screate_simple(mem_rank, mem_full_span, NULL);
      if (memspace >= 0)
      {
        herr_t mem_status = H5Sselect_hyperslab(memspace, H5S_SELECT_SET, mem_origin, NULL, unit_strides.data(), mem_span);
        if (mem_status >= 0)
          ret = H5Dwrite(h1, mem_type_handle, memspace, disk_space_id, transfer_props, first);
        else
          ret = -1;
        H5Dclose(memspace);
      }
      else
        ret = -1;
    }

    H5Sclose(disk_space_id);
    H5Dclose(h1);
  }
  return ret >= 0;
}

template<typename T>
inline bool dataset_append(hid_t grp,
                       const std::string& attribute_name,
                       hsize_t& current,
                       hsize_t ndims,
                       const hsize_t* const dims,
                       const T* const first,
                       hsize_t chunk_len = 1,
                       hid_t transfer_props   = H5P_DEFAULT)
{
  if (grp < 0)
    return true;
  hid_t mem_type_handle = native_type_of(*first);
  hid_t space_handle;
  hid_t memspace;
  hid_t dataset = H5Dopen(grp, attribute_name.c_str(), H5P_DEFAULT);
  std::vector<hsize_t> max_extent(ndims);
  max_extent[0] = H5S_UNLIMITED;
  for (int d = 1; d < ndims; ++d)
    max_extent[d] = dims[d];
  herr_t ret = -1;
  if (dataset < 0)
  {
    current = 0;
    std::vector<hsize_t> chunk_extent(ndims);
    chunk_extent[0] = chunk_len;
    for (int d = 1; d < ndims; ++d)
      chunk_extent[d] = dims[d];
    space_handle = H5Screate_simple(ndims, dims, max_extent.data());
    if (space_handle < 0)
      return false;
    hid_t p = H5Pcreate(H5P_DATASET_CREATE);
    if (p < 0)
    {
      H5Sclose(space_handle);
      return false;
    }
    if (H5Pset_layout(p, H5D_CHUNKED) < 0 || H5Pset_chunk(p, ndims, chunk_extent.data()) < 0)
    {
      H5Pclose(p);
      H5Sclose(space_handle);
      return false;
    }
    dataset = H5Dcreate(grp, attribute_name.c_str(), mem_type_handle, space_handle, H5P_DEFAULT, p, H5P_DEFAULT);
    if (dataset < 0)
    {
      H5Pclose(p);
      H5Sclose(space_handle);
      return false;
    }
    memspace = H5Screate_simple(ndims, dims, NULL);
    if (memspace < 0)
    {
      H5Pclose(p);
      H5Sclose(space_handle);
      H5Dclose(dataset);
      return false;
    }
    ret = H5Dwrite(dataset, mem_type_handle, memspace, space_handle, transfer_props, first);
    current = dims[0];
    H5Pclose(p);
  }
  else
  {
    std::vector<hsize_t> start(ndims);
    std::vector<hsize_t> end(ndims);
    for (int d = 1; d < ndims; ++d)
    {
      start[d] = 0;
      end[d]   = dims[d];
    }
    start[0] = current;
    end[0]   = start[0] + dims[0];
    if (H5Dset_extent(dataset, end.data()) < 0)
    {
      H5Dclose(dataset);
      return false;
    }
    space_handle = H5Dget_space(dataset);
    if (space_handle < 0)
    {
      H5Dclose(dataset);
      return false;
    }
    if (H5Sset_extent_simple(space_handle, ndims, end.data(), max_extent.data()) < 0)
    {
      H5Sclose(space_handle);
      H5Dclose(dataset);
      return false;
    }
    const std::vector<hsize_t> unit_strides(ndims, 1);
    if (H5Sselect_hyperslab(space_handle, H5S_SELECT_SET, start.data(), NULL, unit_strides.data(), dims) < 0)
    {
      H5Sclose(space_handle);
      H5Dclose(dataset);
      return false;
    }
    memspace = H5Screate_simple(ndims, dims, NULL);
    if (memspace < 0)
    {
      H5Sclose(space_handle);
      H5Dclose(dataset);
      return false;
    }
    ret = H5Dwrite(dataset, mem_type_handle, memspace, space_handle, H5P_DEFAULT, first);
    current = end[0];
  }
  H5Sclose(memspace);
  H5Sclose(space_handle);
  H5Dclose(dataset);
  return ret >= 0;
}

}
#endif
