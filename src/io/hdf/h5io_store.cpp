

#include "h5io_store.h"
#include <H5Ipublic.h>
#include <stdexcept>
#include "Transport/MpiContext.h"

namespace simlib
{

h5io_error_silencer global_h5_silencer;

h5io_store::~h5io_store()
{
  close();
  H5Pclose(transfer_props);
  H5Pclose(access_props_id_);
  H5Pclose(create_props_id_);
  H5Pclose(lcpl_id);
}

void h5io_store::close()
{
  while (!group_id.empty())
  {
    hid_t gid = group_id.top();
    group_id.pop();
    scope_labels.pop_back();
    H5Gclose(gid);
  }
  if (file_id != unopened_handle)
    H5Fclose(file_id);
  file_id = unopened_handle;
}

void h5io_store::init_base_access_props()
{
  access_props_id_ = H5Pcreate(H5P_FILE_ACCESS);
  if (access_props_id_ == H5I_INVALID_HID)
    throw std::runtime_error("h5io_store failed to create file access properties!");
  create_props_id_ = H5Pcreate(H5P_FILE_CREATE);
  if (create_props_id_ == H5I_INVALID_HID)
  {
    H5Pclose(access_props_id_);
    throw std::runtime_error("h5io_store failed to create file create properties!");
  }
  lcpl_id = H5Pcreate(H5P_LINK_CREATE);
  if (lcpl_id == H5I_INVALID_HID)
  {
    H5Pclose(access_props_id_);
    H5Pclose(create_props_id_);
    throw std::runtime_error("h5io_store failed to create link create properties!");
  }
  if (H5Pset_create_intermediate_group(lcpl_id, true) < 0)
  {
    H5Pclose(access_props_id_);
    H5Pclose(create_props_id_);
    H5Pclose(lcpl_id);
    throw std::runtime_error("h5io_store failed to set link create properties!");
  }
  transfer_props = H5Pcreate(H5P_DATASET_XFER);
  if (transfer_props == H5I_INVALID_HID)
  {
    H5Pclose(access_props_id_);
    H5Pclose(create_props_id_);
    H5Pclose(lcpl_id);
    throw std::runtime_error("h5io_store failed to create dataset xfer properties!");
  }
}

void h5io_store::apply_file_access_props(MpiContext& comm, bool want_parallel_io)
{
  if (want_parallel_io)
    throw std::runtime_error("h5io_store collective parallel I/O requested but ENABLE_PHDF5 is not enabled!");
  init_base_access_props();
}


bool h5io_store::create(const std::filesystem::path& shard_path, unsigned file_access_flags)
{
  close();
  requested_path_ = shard_path;
  if (locked_readonly_)
    throw std::runtime_error("Cannot create file in read-only mode!");
  file_id = H5Fcreate(shard_path.c_str(), file_access_flags, create_props_id_, access_props_id_);
  return file_id != unopened_handle;
}

bool h5io_store::open(const std::filesystem::path& shard_path, unsigned file_access_flags)
{
  close();
  requested_path_ = shard_path;
  if (locked_readonly_ && file_access_flags != H5F_ACC_RDONLY)
    throw std::runtime_error("Only H5F_ACC_RDONLY is permitted in read-only mode!");
  file_id = H5Fopen(shard_path.c_str(), file_access_flags, access_props_id_);
  return file_id != unopened_handle;
}

bool h5io_store::entry_is_group(const std::string& attribute_name)
{
  if (file_id == unopened_handle)
    return false;
  hid_t p = group_id.empty() ? file_id : group_id.top();
  p       = (attribute_name[0] == '/') ? file_id : p;

  if (H5Lexists(p, attribute_name.c_str(), H5P_DEFAULT) > 0)
  {
#if H5_VERSION_GE(1, 12, 0)
    H5O_info2_t oinfo;
#else
    H5O_info_t oinfo;
#endif
    oinfo.type = H5O_TYPE_UNKNOWN;
    herr_t status;
#if H5_VERSION_GE(1, 12, 0)
    status = H5Oget_info_by_name3(p, attribute_name.c_str(), &oinfo, H5O_INFO_BASIC, H5P_DEFAULT);
#else
    status = H5Oget_info_by_name(p, attribute_name.c_str(), &oinfo, H5P_DEFAULT);
#endif

    if (status < 0 || oinfo.type != H5O_TYPE_GROUP)
      return false;
    return true;
  }
  else
  {
    return false;
  }
}

void h5io_store::push(const std::string& hdf_group_key, bool create_if_absent)
{
  hid_t g = unopened_handle;

  if (file_id == unopened_handle)
    throw std::runtime_error("Failed to open group \"" + hdf_group_key +
                             "\" because file is not open.  Expected file: " + requested_path_);

  hid_t p = group_id.empty() ? file_id : group_id.top();

#if H5_VERSION_GE(1, 12, 0)
  H5O_info2_t oinfo;
#else
  H5O_info_t oinfo;
#endif
  oinfo.type = H5O_TYPE_UNKNOWN;
  if (H5Lexists(p, hdf_group_key.c_str(), H5P_DEFAULT) > 0)
  {
    herr_t status;
#if H5_VERSION_GE(1, 12, 0)
    status = H5Oget_info_by_name3(p, hdf_group_key.c_str(), &oinfo, H5O_INFO_BASIC, H5P_DEFAULT);
#else
    status = H5Oget_info_by_name(p, hdf_group_key.c_str(), &oinfo, H5P_DEFAULT);
#endif
    if (status < 0)
      oinfo.type = H5O_TYPE_UNKNOWN;
  }

  if ((oinfo.type != H5O_TYPE_GROUP) && create_if_absent)
  {
    if (locked_readonly_)
      throw std::runtime_error("Cannot create group in read-only mode!");
    g = H5Gcreate2(p, hdf_group_key.c_str(), lcpl_id, H5P_DEFAULT, H5P_DEFAULT);
  }
  else
  {
    g = H5Gopen2(p, hdf_group_key.c_str(), H5P_DEFAULT);
  }
  if (g != unopened_handle)
  {
    group_id.push(g);
    scope_labels.push_back(hdf_group_key);
  }

  if (!create_if_absent && g < 0)
    throw std::runtime_error("Group \"" + hdf_group_key + "\" not found in file " + requested_path_ +
                             ". Group path: " + current_location_text());
}

void h5io_store::push(const h5io_group_path& hdf_group_key, bool create_if_absent) { push(hdf_group_key.string(), create_if_absent); }

std::string h5io_store::current_location_text() const
{
  std::string joined_path_text;
  for (auto it = scope_labels.begin(); it != scope_labels.end(); it++)
  {
    joined_path_text += *it;
    if (it != scope_labels.end() - 1)
      joined_path_text += "/";
  }

  return joined_path_text;
}

}
