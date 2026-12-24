

#ifndef SIMLIB_H5IO_SLAB_IO_H
#define SIMLIB_H5IO_SLAB_IO_H

#include <array>
#include "h5io_type_map.h"
#include "h5io_shape_traits.h"
#include "h5io_data_adapter.h"

namespace simlib
{
template<typename CT, unsigned NDIMS>
struct h5io_slab_view
{
  static const unsigned int view_rank = NDIMS;

  using element_type = typename container_access<CT>::element_type;
  using SlabShape = h5io_shape_info<element_type, NDIMS>;
  SlabShape disk_shape;
  SlabShape block_shape;
  std::array<hsize_t, SlabShape::rank> block_origin;
  CT& parsed_object_;

  template<typename IT>
  inline h5io_slab_view(CT& a,
                         const std::array<IT, NDIMS>& whole_extent_in,
                         const std::array<IT, NDIMS>& block_extent_in,
                         const std::array<IT, NDIMS>& origin_in)
      : parsed_object_(a)
  {
    static_assert(std::is_unsigned<IT>::value, "only allow unsigned integer types like size_t");
    for (int i = 0; i < view_rank; ++i)
    {
      disk_shape.dims[i]     = static_cast<hsize_t>(whole_extent_in[i]);
      block_shape.dims[i] = static_cast<hsize_t>(block_extent_in[i]);
      block_origin[i]         = static_cast<hsize_t>(origin_in[i]);
    }

    for (int i = view_rank; i < SlabShape::rank; ++i)
      block_origin[i] = 0;
  }

  inline hsize_t size(int i) const { return (i > SlabShape::rank) ? 0 : disk_shape.dims[i]; }

  inline void validateExtents() const
  {
    if (std::any_of(disk_shape.dims, disk_shape.dims + view_rank, [](int i) { return i == 0; }))
      throw std::runtime_error("Zero size detected in some dimensions of file space\n");
    if (std::any_of(block_shape.dims, block_shape.dims + view_rank, [](int i) { return i == 0; }))
      throw std::runtime_error("Zero size detected in some dimensions of chosen file space\n");
    for (int dim = 0; dim < view_rank; dim++)
    {
      if (block_origin[dim] > disk_shape.dims[dim])
        throw std::runtime_error("offset outsdie the bound of file space");
      if (block_origin[dim] + block_shape.dims[dim] > disk_shape.dims[dim])
      {
        std::ostringstream failure_message;
        failure_message << "dim " << dim << " offset " << block_origin[dim] << " + block_shape size "
                << block_shape.dims[dim] << " outsdie the bound of file space " << disk_shape.dims[dim] << std::endl;
        throw std::runtime_error(failure_message.str());
      }
    }
  }

  inline bool containerFits() const
  {
    hsize_t element_total = view_rank > 0 ? 1 : 0;
    for (int dim = 0; dim < view_rank; dim++)
      element_total *= block_shape.dims[dim];
    return element_total > container_access<CT>::elementCount(parsed_object_) ? false : true;
  }

  template<typename IT>
  inline void adoptFileExtent(const std::vector<IT>& file_extent)
  {
    if (file_extent.size() != view_rank)
      throw std::runtime_error("User specified and file space dimensions mismatch!\n");

    for (int dim = 0; dim < view_rank; dim++)
    {
      if (disk_shape.dims[dim] == 0)
        disk_shape.dims[dim] = file_extent[dim];
      else if (disk_shape.dims[dim] != file_extent[dim])
      {
        std::ostringstream failure_message;
        failure_message << "dim " << dim << " user specified size " << disk_shape.dims[dim] << " file space size "
                << file_extent[dim] << " mismatched!" << std::endl;
        throw std::runtime_error(failure_message.str());
      }

      if (block_shape.dims[dim] == 0)
        block_shape.dims[dim] = disk_shape.dims[dim];
    }
  }
};

template<typename CT, unsigned NDIMS>
struct hdf_value_proxy<h5io_slab_view<CT, NDIMS>>
{
  using sample_array = h5io_slab_view<CT, NDIMS>;

  hdf_value_proxy(const sample_array& a) {}

  inline bool read(sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT)
  {
    std::vector<hsize_t> file_extent;
    probeDataExtent<typename sample_array::element_type>(grp, attribute_name, file_extent);
    ref.adoptFileExtent(file_extent);
    ref.validateExtents();
    if (!ref.containerFits())
      container_access<CT>::resize(ref.parsed_object_, ref.block_shape.dims, ref.view_rank);
    return dataset_read(grp, attribute_name.c_str(), ref.disk_shape.rank, ref.disk_shape.dims, ref.block_shape.dims,
                    ref.block_origin.data(),
                    h5io_slab_view<CT, NDIMS>::SlabShape::raw_address_of(container_access<CT>::dataPointer(ref.parsed_object_)),
                    transfer_props);
  }

  inline bool write(const sample_array& ref, hid_t grp, const std::string& attribute_name, hid_t transfer_props = H5P_DEFAULT) const
  {
    ref.validateExtents();
    if (!ref.containerFits())
      throw std::runtime_error("Not large enough container capacity!\n");
    return dataset_write(grp, attribute_name.c_str(), ref.disk_shape.rank, ref.disk_shape.dims, ref.block_shape.dims,
                     ref.block_origin.data(),
                     h5io_slab_view<CT, NDIMS>::SlabShape::raw_address_of(container_access<CT>::dataPointer(ref.parsed_object_)),
                     transfer_props);
  }
};

}
#endif
