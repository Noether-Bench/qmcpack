

#ifndef SIMLIB_WALKER_FILE_FORMAT_H
#define SIMLIB_WALKER_FILE_FORMAT_H

#include <config.h>
#include "h5io_data_adapter.h"
#include "h5io_array_containers.h"
#include "h5io_std_containers.h"

namespace simlib
{
namespace hdf
{
const char config_file_suffix[] = ".config.h5";

const char version[]      = "version";
const char primary_state[]   = "state_0";
const char config_set_key[] = "config_collection";

const char random[]         = "random_state";
const char walker_list[]        = "walker_list";
const char walker_population[]    = "number_of_walkers";
const char weight_dataset[] = "weight_dataset";
const char energy_trace[] = "energy_trace";
const char norm_trace[]   = "norm_trace";
const char mc_status[]     = "mc_status";

const char total_block_count[]     = "NumOfConfigurations";
const char config_name_prefix[] = "config_";

const char coord[] = "coord";
}

struct WalkerFileFormat
{
  enum
  {
    PRIMARY_FIELD = 0,
    SECONDARY_FIELD
  };
  using sample_array = FixedVector<int, 2>;
  sample_array version;

  inline WalkerFileFormat() : version(MC_VERSION_MAJOR, MC_VERSION_MINOR) {}

  inline explicit WalkerFileFormat(int m, int n) : version(m, n) {}

  inline int operator[](int i) const { return version[i]; }

  inline int& operator[](int i) { return version[i]; }

  inline bool operator==(const WalkerFileFormat& other) const
  {
    return (version[0] == other.version[0] && version[1] == other.version[1]);
  }

  inline bool operator!=(const WalkerFileFormat& other) const
  {
    return (version[0] != other.version[0] || version[1] != other.version[1]);
  }

  inline int versionCode() const { return version[0] * 100 + version[1]; }

  inline bool operator>=(const WalkerFileFormat& other) const { return versionCode() >= other.versionCode(); }

  inline bool operator<(const WalkerFileFormat& other) const { return versionCode() < other.versionCode(); }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    hdf_value_proxy<sample_array> vin(version);
    return vin.read(version, grp, attribute_name, transfer_props);
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    hdf_value_proxy<sample_array> num_formatter(version);
    return num_formatter.write(version, grp, attribute_name, transfer_props);
  }
};

inline std::ostream& operator<<(std::ostream& out, const WalkerFileFormat& v)
{
  out << v[0] << " " << v[1];
  return out;
}

inline std::istream& operator>>(std::istream& is, WalkerFileFormat& v)
{
  is >> v[0] >> v[1];
  return is;
}

template<>
struct hdf_value_proxy<WalkerFileFormat>
{
  hdf_value_proxy(const WalkerFileFormat& a) {}

  inline bool read(WalkerFileFormat& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    hdf_value_proxy<WalkerFileFormat::sample_array> vin(ref.version);
    return vin.read(ref.version, grp, attribute_name, transfer_props);
  }

  inline bool write(const WalkerFileFormat& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    hdf_value_proxy<WalkerFileFormat::sample_array> num_formatter(ref.version);
    return num_formatter.write(ref.version, grp, attribute_name, transfer_props);
  }
};

}
#endif
