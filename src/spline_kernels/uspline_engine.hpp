

#ifndef SIMLIB_USPLINE_ENGINE_HPP
#define SIMLIB_USPLINE_ENGINE_HPP

#include "spline_storage_traits.hpp"
#include "hdf/h5io_store.h"

namespace simlib
{
template<typename T, unsigned D>
class uspline_engine
{
public:
  using component_type  = typename spline_storage_traits<T, D>::component_type;
  using value_type = typename spline_storage_traits<T, D>::value_type;
  using SplineTable = typename spline_storage_traits<T, D>::SplineTable;
  SplineTable& spline_ref;

  uspline_engine(SplineTable& s) : spline_ref(s) {}
};

template<unsigned DIM>
struct extent_setter
{};

template<>
struct extent_setter<4>
{
  template<typename sample_array>
  static void fill_hdf_extents(sample_array& a, hsize_t* dims)
  {
    dims[0] = a.spline_ref.x_axis.num + 3;
    dims[1] = a.spline_ref.y_axis.num + 3;
    dims[2] = a.spline_ref.z_axis.num + 3;
    dims[3] = a.spline_ref.z_step;
  }
};

template<>
struct extent_setter<2>
{
  template<typename sample_array>
  static void fill_hdf_extents(sample_array& a, hsize_t* dims)
  {
    dims[0] = a.spline_ref.x_axis.num + 2;
    dims[1] = a.spline_ref.x_pitch;
  }
};

template<typename T, unsigned D>
struct hdf_value_proxy<uspline_engine<T, D>> : public h5io_shape_info<T, D + 1>
{
  using value_type = T;
  using ParentTable       = h5io_shape_info<T, D + 1>;
  using ParentTable::dims;
  using ParentTable::raw_address_of;
  using sample_array = uspline_engine<T, D>;

  inline hdf_value_proxy(const sample_array& a) { extent_setter<D + 1>::fill_hdf_extents(a, dims); }

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  { return dataset_read(grp, attribute_name, raw_address_of(ref.spline_ref.param_vec), transfer_props); }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  { return dataset_write(grp, attribute_name.c_str(), ParentTable::rank, dims, raw_address_of(ref.spline_ref.param_vec), transfer_props); }
};

}

#endif
