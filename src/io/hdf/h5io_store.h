
#ifndef SIMLIB_H5IO_STORE_H
#define SIMLIB_H5IO_STORE_H

#include <H5Ipublic.h>
#include <config.h>
#include "h5io_type_map.h"
#include "h5io_shape_traits.h"
#include "h5io_data_adapter.h"
#include "h5io_error_silencer.h"
#include "h5io_group_path.h"
#include "h5io_array_containers.h"
#include "h5io_std_containers.h"
#include "h5io_slab_io.h"

#include <filesystem>
#include <stack>


class MpiContext;

namespace simlib
{

extern h5io_error_silencer global_h5_silencer;

class h5io_store
{
private:
  static const hid_t unopened_handle = -1;
  const bool locked_readonly_{false};
  hid_t create_props_id_{H5I_INVALID_HID};
  hid_t access_props_id_{H5I_INVALID_HID};
  hid_t file_id{unopened_handle};
  hid_t transfer_props{H5I_INVALID_HID};
  hid_t lcpl_id{H5I_INVALID_HID};
  std::stack<hid_t> group_id;
  std::vector<std::string> scope_labels;

  std::string requested_path_;

  void init_base_access_props();
  void apply_file_access_props(MpiContext& comm, bool want_parallel_io);

public:
  template<class ParallelContext, typename = std::enable_if_t<!std::is_same_v<std::decay_t<ParallelContext>, h5io_store>>>
  h5io_store(ParallelContext& c, bool want_parallel_io = false) : locked_readonly_(!want_parallel_io)
  {
    if (!h5io_error_silencer::silencing_active)
      throw std::runtime_error("HDF5 library warnings and errors not suppressed from output.\n");
    apply_file_access_props(c, want_parallel_io);
  }

  h5io_store()
  {
    if (!h5io_error_silencer::silencing_active)
      throw std::runtime_error("HDF5 library warnings and errors not suppressed from output.\n");
    init_base_access_props();
  }
  ~h5io_store();

  hid_t getFileHandle() const { return file_id; }

  bool create(const std::filesystem::path& shard_path, unsigned file_access_flags = H5F_ACC_TRUNC);

  bool open(const std::filesystem::path& shard_path, unsigned file_access_flags = H5F_ACC_RDWR);

  void close();

  inline void flush()
  {
    if (locked_readonly_)
      throw std::runtime_error("Cannot flush file in read-only mode!");
    if (file_id != unopened_handle)
      if (H5Fflush(file_id, H5F_SCOPE_LOCAL) < 0)
        throw std::runtime_error("H5Fflush failed.");
  }

  inline bool periodic_ends() { return file_id == unopened_handle; }

  bool entry_is_group(const std::string& attribute_name);

  bool has_dataset(const std::string& attribute_name)
  {
    hid_t p = group_id.empty() ? file_id : group_id.top();
    int type_probe;
    hdf_value_proxy<int> e(type_probe);
    return e.probe_presence(p, attribute_name);
  }

  template<typename T>
  bool has_dataset_of_type(const std::string& attribute_name)
  {
    hid_t p = group_id.empty() ? file_id : group_id.top();
    T type_probe;
    hdf_value_proxy<T> e(type_probe);
    return e.probe_stored_type(p, attribute_name);
  }

  inline hid_t top() const { return group_id.empty() ? file_id : group_id.top(); }

  inline bool all_groups_closed() { return group_id.empty(); }

  void push(const std::string& hdf_group_key, bool create_if_absent = true);
  void push(const h5io_group_path& hdf_group_key, bool create_if_absent = true);


  inline void pop()
  {
    if (file_id == unopened_handle || group_id.empty())
      return;
    hid_t g = group_id.top();
    group_id.pop();
    scope_labels.pop_back();
    herr_t err = H5Gclose(g);
    if (err < 0)
      throw std::runtime_error("H5Gclose failed with error.");
  }

  std::string current_location_text() const;

  template<typename T>
  bool queryExtent(const std::string& attribute_name, std::vector<int>& extent_out)
  {
    hid_t p = group_id.empty() ? file_id : group_id.top();
    return probeDataExtent<T>(p, attribute_name, extent_out);
  }

  template<typename T>
  bool storeValue(const T& data, const std::string& attribute_name)
  {
    if (locked_readonly_)
      throw std::runtime_error("Cannot write data in read-only mode!");
    hid_t p = group_id.empty() ? file_id : group_id.top();
    hdf_value_proxy<typename std::remove_const<T>::type> e(data);
    return e.write(data, p, attribute_name, transfer_props);
  }

  template<typename T>
  void write(const T& data, const std::string& attribute_name)
  {
    if (!storeValue(data, attribute_name))
    {
      throw std::runtime_error("HDF5 write failure in h5io_store::write " + attribute_name);
    }
  }

  template<typename T>
  [[nodiscard]] hsize_t append(T& data, const std::string& attribute_name, const hsize_t next_row_index)
  {
    auto row_cursor = next_row_index;
    if (!appendRow(data, attribute_name, row_cursor))
    {
      throw std::runtime_error("HDF5 append failure in h5io_store::appendRow!" + attribute_name);
    }
    return row_cursor;
  }

  template<typename T>
  bool appendRow(T& data, const std::string& attribute_name, hsize_t& next_row_index)
  {
    if (locked_readonly_)
      throw std::runtime_error("Cannot append data in read-only mode!");
    hid_t p = group_id.empty() ? file_id : group_id.top();
    hdf_value_proxy<typename std::remove_const<T>::type> e(data);
    return e.append(data, p, attribute_name, next_row_index, transfer_props);
  }

  template<typename T, typename IT, std::size_t NDIMS>
  void storeReshapedBlock(T& data, const std::array<IT, NDIMS>& dataset_extent, const std::string& attribute_name)
  {
    std::array<hsize_t, NDIMS> full_dims, per_rank_sizes, offsets;
    for (int dim = 0; dim < NDIMS; dim++)
    {
      full_dims[dim] = static_cast<hsize_t>(dataset_extent[dim]);
      per_rank_sizes[dim]  = static_cast<hsize_t>(dataset_extent[dim]);
      offsets[dim] = 0;
    }

    h5io_slab_view<T, NDIMS> pxy(data, full_dims, per_rank_sizes, offsets);
    write(pxy, attribute_name);
  }

  template<typename T, typename = std::enable_if_t<!std::is_const<T>::value>>
  bool loadValue(T& data, const std::string& attribute_name)
  {
    hid_t p = group_id.empty() ? file_id : group_id.top();
    hdf_value_proxy<T> e(data);
    return e.read(data, p, attribute_name, transfer_props);
  }

  template<typename T, typename = std::enable_if_t<!std::is_const<T>::value>>
  void read(T& data, const std::string& attribute_name)
  {
    if (!loadValue(data, attribute_name))
    {
      throw std::runtime_error("HDF5 read failure in h5io_store::read " + attribute_name);
    }
  }

  template<typename T, typename IT, std::size_t NDIMS, typename = std::enable_if_t<!std::is_const<T>::value>>
  void loadReshapedBlock(T& data, const std::array<IT, NDIMS>& dataset_extent, const std::string& attribute_name)
  {
    std::array<hsize_t, NDIMS> full_dims, per_rank_sizes, offsets;
    for (int dim = 0; dim < NDIMS; dim++)
    {
      full_dims[dim] = static_cast<hsize_t>(dataset_extent[dim]);
      per_rank_sizes[dim]  = static_cast<hsize_t>(dataset_extent[dim]);
      offsets[dim] = 0;
    }

    h5io_slab_view<T, NDIMS> pxy(data, full_dims, per_rank_sizes, offsets);
    read(pxy, attribute_name);
  }

  template<typename T, typename IT, std::size_t NDIMS, typename = std::enable_if_t<!std::is_const<T>::value>>
  void loadBlockSubset(T& data, const std::array<IT, NDIMS>& subset_spec, const std::string& attribute_name)
  {
    std::array<hsize_t, NDIMS> full_dims, per_rank_sizes, offsets;
    for (int dim = 0; dim < NDIMS; dim++)
    {
      full_dims[dim] = 0;
      if (subset_spec[dim] < 0)
      {
        per_rank_sizes[dim]  = 0;
        offsets[dim] = 0;
      }
      else
      {
        per_rank_sizes[dim]  = 1;
        offsets[dim] = static_cast<hsize_t>(subset_spec[dim]);
      }
    }

    h5io_slab_view<T, NDIMS> pxy(data, full_dims, per_rank_sizes, offsets);
    read(pxy, attribute_name);
  }
};

}
#endif
