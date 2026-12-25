
#include "BinnedValueGrid.h"

#include <hdf5.h>
#include <functional>

#ifndef NDEBUG
#include <numeric>
#endif

#include "CoreData/AttributeCollection.h"
#include "MiscTools/text_helpers.h"
#include "CoreContainers/CoreArray.h"
#include "AnchorPoints.h"
#include "Threading/OmpSupport.h"

namespace simlib
{
using std::acos;
using std::atan2;
using std::cos;
using std::floor;
using std::sin;
using std::sqrt;

template<typename ELEM_TYPE>
BinnedValueGrid<ELEM_TYPE>::BinnedValueGrid(SpatialBinnerInput& sgi,
                               const AnchorPoints::LabeledPoints& anchor_points,
                               const int value_count,
                               const bool wrap_around)
    : BinnedValueGrid(sgi, anchor_points, 0, value_count, wrap_around)
{}

template<typename ELEM_TYPE>
BinnedValueGrid<ELEM_TYPE>::BinnedValueGrid(SpatialBinnerInput& sgi,
                               const AnchorPoints::LabeledPoints& anchor_points,
                               const int ndp,
                               const int value_count,
                               const bool wrap_around)
    : input_settings(sgi), grid_particle_total_(ndp), wrap_around_(wrap_around), anchor_map_(anchor_points), value_count_per_zone_(value_count)
{
  bool setup_ok = setupCoordSystem();
  if (!setup_ok)
    throw std::runtime_error("BinnedValueGrid initialization failed");
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::computeFrames(const SpatialBinnerInput& input, const LabeledPoints& anchor_points, FrameTensor& cell_tensor, FrameTensor& frame_inverse)
{
  auto& dim_labels = input.get_dim_labels();
  auto& dim_first_ref    = input.get_dim_first_ref();
  auto& dim_second_ref    = input.get_dim_second_ref();
  auto& dim_scales = input.get_dim_scales();
  auto& dim_grids  = input.get_dim_grids();

  for (int dim_id = 0; dim_id < CORE_DIM; ++dim_id)
  {
    WorkFloat scale_factor = dim_scales[dim_id];
    for (int d = 0; d < CORE_DIM; d++)
      cell_tensor(d, dim_id) = scale_factor * (anchor_points.at(dim_first_ref[dim_id])[d] - anchor_points.at(dim_second_ref[dim_id])[d]);
  }
  frame_inverse = invert_tensor(cell_tensor);
}

template<typename ELEM_TYPE>
bool BinnedValueGrid<ELEM_TYPE>::setupCoordSystem()
{
  using GeometryKind   = SpatialBinnerInput::GeometryKind;
  bool setup_ok = false;
  switch (input_settings.get_frame_kind())
  {
  case (GeometryKind::ABSOLUTE):
    setup_ok = setupRectilinear(input_settings, anchor_map_);
    break;
  case (GeometryKind::TUBE_COORDS):
    setup_ok = setupCylindrical(input_settings, anchor_map_);
    break;
  case (GeometryKind::SPHERE_COORDS):
    setup_ok = setupSpherical(input_settings, anchor_map_);
    break;
  }
  return setup_ok;
}

template<typename ELEM_TYPE>
bool BinnedValueGrid<ELEM_TYPE>::setupRectilinear(const SpatialBinnerInput& input, const LabeledPoints& anchor_points)
{

  base_point_ = resolveOriginPoint(input, anchor_points);
  computeFrames(input, anchor_points, frame_vectors_, frame_inverse_);


  finalizeLayout();

  packToArrays();

  return true;
}

template<typename ELEM_TYPE>
bool BinnedValueGrid<ELEM_TYPE>::setupCylindrical(const SpatialBinnerInput& input, const LabeledPoints& anchor_points)
{

  base_point_ = resolveOriginPoint(input, anchor_points);
  computeFrames(input, anchor_points, frame_vectors_, frame_inverse_);

  finalizeLayout();

  packToArrays();

  return true;
}

template<typename ELEM_TYPE>
bool BinnedValueGrid<ELEM_TYPE>::setupSpherical(const SpatialBinnerInput& input, const LabeledPoints& anchor_points)
{

  base_point_ = resolveOriginPoint(input, anchor_points);
  computeFrames(input, anchor_points, frame_vectors_, frame_inverse_);

  finalizeLayout();

  packToArrays();

  return true;
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::print_summary(std::ostream& os, const std::string& indent)
{
  os << indent + "SpatialBinner" << std::endl;
  std::string s;
  using GeometryKind = SpatialBinnerInput::GeometryKind;
  switch (input_settings.get_frame_kind())
  {
  case GeometryKind::ABSOLUTE:
    s = "cartesian";
    break;
  case GeometryKind::TUBE_COORDS:
    s = "cylindrical";
    break;
  case GeometryKind::SPHERE_COORDS:
    s = "spherical";
    break;
  default:
    break;
  }
  auto& agr         = input_settings.get_dim_grids();
  auto& dim_labels = input_settings.get_dim_labels();
  os << indent + "  SpatialBinnerInput::lookup_input_ename_value(input_settings.get_frame_kind()  = " + s << std::endl;
  os << indent + "  zone_count_      = " << zone_count_ << std::endl;
  os << indent + "  cell_tensor  = " << frame_vectors_ << std::endl;
  os << indent + "  frame_inverse = " << frame_inverse_ << std::endl;
  for (int d = 0; d < CORE_DIM; d++)
  {
    os << indent + "  axis " << dim_labels[d] << ":" << std::endl;
    os << indent + "    coord_min = " << agr[d].coord_min << std::endl;
    os << indent + "    coord_max = " << agr[d].coord_max << std::endl;
    os << indent + "    du   = " << 1.0 / static_cast<double>(agr[d].odu) << std::endl;
    os << indent + "    dm   = " << dm_[d] << std::endl;
    os << indent + "    fine_cell_map = ";
    for (int g = 0; g < bin_index_map_[d].size(); g++)
    {
      os << bin_index_map_[d][g] << " ";
    }
    os << std::endl;
  }
  os << indent + "end BinnedValueGrid" << std::endl;
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::declareGridDatasets(h5io_store& file, int grid_number)
{
  using intGridMatrix = Table2D<int>;
  intGridMatrix int_attr_table;
  std::vector<int> ng(1);
  int label_offset = 1;
  std::stringstream ss;
  ss << grid_number + label_offset;
  h5io_group_path h5_group_path{"spatialbinner" + ss.str()};
  output_writer_ = std::make_shared<ObservableWriter>(h5_group_path);
  auto& oh           = *output_writer_;
  ng[0]              = value_count_per_zone_ * zone_count_;
  oh.set_shape(ng, pool_offset_);

  auto& agr = input_settings.get_dim_grids();
  std::vector<int> dim_count(CORE_DIM);
  for (int id = 0; id < CORE_DIM; ++id)
  {
    dim_count[id] = agr[id].dim_count;
  }

  int coord = static_cast<int>(input_settings.get_frame_kind());
  oh.appendProperty(const_cast<int&>(coord), "coordinate", file);
  oh.appendProperty(const_cast<int&>(zone_count_), "ndomains", file);
  oh.appendProperty(const_cast<int&>(value_count_per_zone_), "value_count_per_zone_", file);
  oh.appendProperty(const_cast<WorkFloat&>(grid_volume_), "box_volume", file);
  oh.appendProperty(const_cast<Table2D<WorkFloat>&>(zone_volumes_), "domain_volumes", file);
  oh.appendProperty(const_cast<Table2D<WorkFloat>&>(zone_centers_), "domain_centers", file);
  oh.appendProperty(const_cast<SpacePoint&>(base_point_), "origin", file);
  oh.appendProperty(const_cast<FullTensor<WorkFloat, CORE_DIM>&>(frame_vectors_), "cell_tensor", file);
  oh.appendProperty(const_cast<FullTensor<WorkFloat, CORE_DIM>&>(frame_inverse_), "frame_inverse", file);
  oh.appendProperty(const_cast<Table2D<WorkFloat>&>(zone_widths_), "domain_uwidths", file);
  std::map<std::string, int> label_code_map;
  label_code_map["x"]     = 0;
  label_code_map["y"]     = 1;
  label_code_map["z"]     = 2;
  label_code_map["r"]     = 0;
  label_code_map["phi"]   = 1;
  label_code_map["theta"] = 2;
  std::array<int, CORE_DIM> dim_codes;
  auto& dim_labels = input_settings.get_dim_labels();
  for (int d = 0; d < CORE_DIM; d++)
  {
    dim_codes[d] = label_code_map[dim_labels[d]];
  }
  int n;
  const int ni = 3;
  std::array<int*, ni> int_attr_ptrs;
  std::array<std::string, ni> int_attr_names;
  n        = 0;
  int_attr_ptrs[n]  = dim_codes.data();
  int_attr_names[n] = "dim_codes";
  n++;
  int_attr_ptrs[n]  = dim_count.data();
  int_attr_names[n] = "dim_count";
  n++;
  int_attr_ptrs[n]  = (int*)dm_;
  int_attr_names[n] = "dm";
  n++;
  const int nr = 3;
  std::array<WorkFloat*, nr> real_attr_ptrs;
  std::array<std::string, nr> real_attr_names;
  n        = 0;
  real_attr_ptrs[n]  = (WorkFloat*)inv_width_;
  real_attr_names[n] = "odu";
  n++;
  real_attr_ptrs[n]  = (WorkFloat*)lower_bounds_;
  real_attr_names[n] = "coord_min";
  n++;
  real_attr_ptrs[n]  = (WorkFloat*)upper_bounds_;
  real_attr_names[n] = "coord_max";
  n++;
  int_attr_table.resize(CORE_DIM, 1);
  for (int i = 0; i < ni; i++)
  {
    for (int d = 0; d < CORE_DIM; d++)
      int_attr_table(d, 0) = int_attr_ptrs[i][d];
    oh.appendProperty(const_cast<intGridMatrix&>(int_attr_table), int_attr_names[i], file);
  }
  Table2D<WorkFloat> real_attr_table;
  real_attr_table.resize(CORE_DIM, 1);
  for (int i = 0; i < nr; i++)
  {
    for (int d = 0; d < CORE_DIM; d++)
      real_attr_table(d, 0) = real_attr_ptrs[i][d];
    oh.appendProperty(const_cast<Table2D<WorkFloat>&>(real_attr_table), real_attr_names[i], file);
  }
  for (int d = 0; d < CORE_DIM; d++)
  {
    int axis_grid_points = bin_index_map_[d].size();
    int_attr_table.resize(axis_grid_points, 1);
    for (int i = 0; i < axis_grid_points; i++)
    {
      int bin_zone   = bin_index_map_[d][i];
      int_attr_table(i, 0) = bin_zone;
    }
    int dim_number           = d + 1;
    std::string bin_map_name = "fine_cell_map" + int_to_text(dim_number);
    oh.appendProperty(const_cast<intGridMatrix&>(int_attr_table), bin_map_name, file);
  }
  return;
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::write(h5io_store& file) const
{
  if (output_writer_)
  {
    if constexpr (std::is_same<WorkFloat, MCTraits::FullReal>::value)
    {
      output_writer_->write(storage_.data(), file);
    }
    else
    {
      std::vector<MCTraits::FullReal> full_prec_values(storage_.size(), 0.0);
      std::copy_n(storage_.begin(), storage_.size(), full_prec_values.begin());
      assert(!storage_.empty());
      output_writer_->write(full_prec_values.data(), file);
    }
    file.pop();
  }
  return;
}

template<typename ELEM_TYPE>
typename BinnedValueGrid<ELEM_TYPE>::SpacePoint BinnedValueGrid<ELEM_TYPE>::resolveOriginPoint(const SpatialBinnerInput& input, const LabeledPoints& anchor_points)
{
  const std::string& origin_first_ref = input.get_origin_first_ref();
  const std::string& origin_second_ref = input.get_origin_second_ref();

  if (origin_first_ref.size() > 0 && origin_second_ref.size() > 0)
  {
    return anchor_points.at(origin_first_ref) + input.get_origin_ratio() * (anchor_points.at(origin_second_ref) - anchor_points.at(origin_first_ref));
  }
  else if (origin_first_ref.size() > 0)
    return anchor_points.at(origin_first_ref);
  else
    return anchor_points.at("zero");
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::finalizeLayout()
{
  auto& dim_grids = input_settings.get_dim_grids();
  dm_[0] = dim_grids[1].dim_count * dim_grids[2].dim_count;
  dm_[1] = dim_grids[2].dim_count;
  dm_[2] = 1;

  zone_count_ = dim_grids[0].dim_count * dim_grids[1].dim_count * dim_grids[2].dim_count;

  storage_.resize(zone_count_ * value_count_per_zone_);

  grid_volume_ = std::abs(det(frame_vectors_)) * 8.0;

  zone_volumes_.resize(zone_count_, 1);
  zone_centers_.resize(zone_count_, CORE_DIM);
  zone_widths_.resize(zone_count_, CORE_DIM);
  std::vector<WorkFloat> segment_centers[CORE_DIM];
  std::vector<WorkFloat> segment_widths[CORE_DIM];

  auto& agr = dim_grids;

  for (int d = 0; d < CORE_DIM; d++)
  {
    int num_segments = agr[d].fine_steps_per_interval.size();
    run_log() << "num_segments " << d << " " << num_segments << std::endl;
    segment_centers[d].resize(num_segments);
    segment_widths[d].resize(num_segments);
    segment_widths[d][0]  = agr[d].fine_steps_per_interval[0] / agr[d].odu;
    segment_centers[d][0] = segment_widths[d][0] / 2.0 + agr[d].coord_min;
    for (int i = 1; i < num_segments; i++)
    {
      segment_widths[d][i]  = agr[d].fine_steps_per_interval[i] / agr[d].odu;
      segment_centers[d][i] = segment_centers[d][i - 1] + .5 * (segment_widths[d][i] + segment_widths[d][i - 1]);
    }
  }
  SpacePoint du, uc, ubc, rc;
  WorkFloat vol        = 0.0;
  WorkFloat volume_factor     = std::abs(det(frame_vectors_));
  using GeometryKind = SpatialBinnerInput::GeometryKind;
  const GeometryKind frame_kind = input_settings.get_frame_kind();
  auto mapCellToFrame = [frame_kind](SpacePoint& uc, SpacePoint& du, WorkFloat& vol) {
    switch (frame_kind)
    {
    case GeometryKind::ABSOLUTE:
      vol = du[0] * du[1] * du[2];
      break;
    case GeometryKind::TUBE_COORDS:
      uc[1] = 2.0 * M_PI * uc[1] - M_PI;
      du[1] = 2.0 * M_PI * du[1];
      vol   = uc[0] * du[0] * du[1] * du[2];
      break;
    case GeometryKind::SPHERE_COORDS:
      uc[1] = 2.0 * M_PI * uc[1] - M_PI;
      du[1] = 2.0 * M_PI * du[1];
      uc[2] = M_PI * uc[2];
      du[2] = M_PI * du[2];
      vol   = (uc[0] * uc[0] + du[0] * du[0] / 12.0) * du[0]
          * du[1]
          * 2.0 * sin(uc[2]) * sin(.5 * du[2]);
      break;
    default:
      break;
    }
  };
  for (int i = 0; i < agr[0].dim_count; i++)
  {
    for (int j = 0; j < agr[1].dim_count; j++)
    {
      for (int k = 0; k < agr[2].dim_count; k++)
      {
        int flat_zone = dm_[0] * i + dm_[1] * j + dm_[2] * k;
        du[0]       = segment_widths[0][i];
        du[1]       = segment_widths[1][j];
        du[2]       = segment_widths[2][k];
        uc[0]       = segment_centers[0][i];
        uc[1]       = segment_centers[1][j];
        uc[2]       = segment_centers[2][k];
        mapCellToFrame(uc, du, vol);
        switch (frame_kind)
        {
        case (GeometryKind::ABSOLUTE):
          ubc = uc;
          break;
        case (GeometryKind::TUBE_COORDS):
          ubc[0] = uc[0] * cos(uc[1]);
          ubc[1] = uc[0] * sin(uc[1]);
          ubc[2] = uc[2];
          break;
        case (GeometryKind::SPHERE_COORDS):
          ubc[0] = uc[0] * sin(uc[2]) * cos(uc[1]);
          ubc[1] = uc[0] * sin(uc[2]) * sin(uc[1]);
          ubc[2] = uc[0] * cos(uc[2]);
          break;
        default:
          break;
        }
        vol *= volume_factor;
        rc = dot(frame_vectors_, ubc) + base_point_;
        zone_volumes_(flat_zone, 0) = vol;
        for (int d = 0; d < CORE_DIM; d++)
        {
          zone_widths_(flat_zone, d) = du[d];
          zone_centers_(flat_zone, d) = rc[d];
        }
      }
    }
  }

  for (int d = 0; d < CORE_DIM; d++)
  {
    du[d] = agr[d].coord_max - agr[d].coord_min;
    uc[d] = .5 * (agr[d].coord_max + agr[d].coord_min);
  }
  mapCellToFrame(uc, du, vol);
  grid_volume_ = vol * det(frame_vectors_);

  return;
}

#define BinnedValueGrid_CHECK

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::accumulate(const ParticleCoordList& R,
                                   const Table2D<WorkFloat>& values,
                                   std::vector<bool>& outside_flags,
                                   const SeparationTableAB& pair_distances)
{
  accumulate(R, values, outside_flags);
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::accumulate(const ParticleCoordList& R,
                                   const Table2D<WorkFloat>& values,
                                   std::vector<bool>& outside_flags)
{
  int p, v;
  int num_sample_particles = values.first_dim_size();
  int value_count    = values.second_dim_size();
  int iu[CORE_DIM];
  const WorkFloat inv_two_pi = 1.0 / (2.0 * M_PI);
  using GeometryKind = SpatialBinnerInput::GeometryKind;
  auto& agr       = input_settings.get_dim_grids();
  std::fill(outside_flags.begin(), outside_flags.end(), true);

  switch (input_settings.get_frame_kind())
  {
  case GeometryKind::ABSOLUTE:
    if (input_settings.hasWrapAround())
    {
      auto clamped_bin_index = [this](int d, const auto& u) {
        int unclamped_bin = floor((u[d] - this->lower_bounds_[d]) * this->inv_width_[d]);
        if (unclamped_bin == bin_index_map_[d].size())
          return unclamped_bin - 1;
        else if (unclamped_bin == -1)
          return 0;
        else
          return unclamped_bin;
      };
      for (p = 0; p < num_sample_particles; p++)
      {
        outside_flags[p] = false;
        SpacePoint u              = dot(frame_inverse_, (R[p] - base_point_));
        try
        {
          for (int d = 0; d < CORE_DIM; ++d)
            iu[d] = bin_index_map_[d].at(clamped_bin_index(d, u));
        }
        catch (const std::exception& exc)
        {
          std::ostringstream error;
          error << "BinnedValueGrid: particle_entry: " << p << " position: " << R[p] << " u: " << u + base_point_ << "   u-org: " << u
                << '\n'
                << "which maps to ";
          for (int d = 0; d < CORE_DIM; ++d)
            error << clamped_bin_index(d, u) << ",  coord_min: " << lower_bounds_[d] << "  coord_max: " << upper_bounds_[d] << "  odu: " << inv_width_[d]
                  << '\n';
          error
              << "which falls outside of the cell, for a periodic system all particle positions must be in the cell!\n";
          error << "It is very likely you have not set up your space grid correctly.\n";
          std::throw_with_nested(std::runtime_error(error.str()));
        }
        int pool_index = pool_offset_;
        for (int d = 0; d < CORE_DIM; ++d)
          pool_index += value_count * dm_[d] * iu[d];
        for (v = 0; v < value_count; v++, pool_index++)
          storage_[pool_index] += values(p, v);
      }
    }
    break;
  case GeometryKind::TUBE_COORDS:
    for (p = 0; p < num_sample_particles; p++)
    {
      SpacePoint ub = dot(frame_inverse_, (R[p] - base_point_));
      SpacePoint u{sqrt(ub[0] * ub[0] + ub[1] * ub[1]), static_cast<WorkFloat>(atan2(ub[1], ub[0]) * inv_two_pi + .5), ub[2]};
      if (u[0] > lower_bounds_[0] && u[0] < upper_bounds_[0] && u[1] > lower_bounds_[1] && u[1] < upper_bounds_[1] && u[2] > lower_bounds_[2] &&
          u[2] < upper_bounds_[2])
      {
        outside_flags[p] = false;
        iu[0]                = bin_index_map_[0][floor((u[0] - lower_bounds_[0]) * inv_width_[0])];
        iu[1]                = bin_index_map_[1][floor((u[1] - lower_bounds_[1]) * inv_width_[1])];
        iu[2]                = bin_index_map_[2][floor((u[2] - lower_bounds_[2]) * inv_width_[2])];
        int pool_index        = pool_offset_ + value_count * (dm_[0] * iu[0] + dm_[1] * iu[1] + dm_[2] * iu[2]);
        for (v = 0; v < value_count; v++, pool_index++)
          storage_[pool_index] += values(p, v);
      }
    }
    break;
  case GeometryKind::SPHERE_COORDS:
    for (p = 0; p < num_sample_particles; p++)
    {
      SpacePoint ub = dot(frame_inverse_, (R[p] - base_point_));
      SpacePoint u;
      u[0] = sqrt(ub[0] * ub[0] + ub[1] * ub[1] + ub[2] * ub[2]);
      u[1] = atan2(ub[1], ub[0]) * inv_two_pi + .5;
      u[2] = acos(ub[2] / u[0]) * inv_two_pi * 2.0;
      if (u[0] > lower_bounds_[0] && u[0] < upper_bounds_[0] && u[1] > lower_bounds_[1] && u[1] < upper_bounds_[1] && u[2] > lower_bounds_[2] &&
          u[2] < upper_bounds_[2])
      {
        outside_flags[p] = false;
        iu[0]                = bin_index_map_[0][floor((u[0] - lower_bounds_[0]) * inv_width_[0])];
        iu[1]                = bin_index_map_[1][floor((u[1] - lower_bounds_[1]) * inv_width_[1])];
        iu[2]                = bin_index_map_[2][floor((u[2] - lower_bounds_[2]) * inv_width_[2])];
        int pool_index        = pool_offset_ + value_count * (dm_[0] * iu[0] + dm_[1] * iu[1] + dm_[2] * iu[2]);
        for (v = 0; v < value_count; v++, pool_index++)
          storage_[pool_index] += values(p, v);
      }
    }
    break;
  default:
    run_log() << "  coordinate type must be cartesian, cylindrical, spherical" << std::endl;
    throw std::runtime_error("SpatialBinner<ELEM_TYPE>::tally_walker_energies received an invalid coordinate type");
  }
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::packToArrays()
{
  auto& agr = input_settings.get_dim_grids();
  for (int id = 0; id < CORE_DIM; ++id)
  {
    inv_width_[id]  = agr[id].odu;
    lower_bounds_[id] = agr[id].coord_min;
    upper_bounds_[id] = agr[id].coord_max;
    bin_index_map_[id].resize(floor((upper_bounds_[id] - lower_bounds_[id]) * inv_width_[id] + .5));
    bin_index_map_[id] = agr[id].fine_cell_map;
  }
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::sum(const PooledValues& buf, WorkFloat* out_values)
{
  for (int v = 0; v < value_count_per_zone_; v++)
  {
    out_values[v] = 0.0;
  }
  for (int i = 0, n = pool_offset_; i < zone_count_; i++, n += value_count_per_zone_)
  {
    for (int v = 0; v < value_count_per_zone_; v++)
    {
      out_values[v] += storage_[n + v];
    }
  }
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::merge_tallies(BinnedValueGrid& merged_grid, const RefList<BinnedValueGrid> grid_for_each_cohort)
{
  assert(!grid_for_each_cohort.empty());
  for (BinnedValueGrid& cohort_grid : grid_for_each_cohort)
  {
    std::transform(merged_grid.storage_.begin(), merged_grid.storage_.end(), cohort_grid.storage_.begin(),
                   merged_grid.storage_.begin(), std::plus<>{});
    cohort_grid.zero();
  }
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::scaleByWeight(ELEM_TYPE inverseWeight)
{
  std::transform(storage_.begin() + pool_offset_, storage_.end(), storage_.begin() + pool_offset_,
                 [inverseWeight](ELEM_TYPE value) { return value * inverseWeight; });
}

template<typename ELEM_TYPE>
void BinnedValueGrid<ELEM_TYPE>::zero()
{
  std::fill(storage_.begin(), storage_.end(), 0.0);
}

template<typename ELEM_TYPE>
bool BinnedValueGrid<ELEM_TYPE>::validate_layout(void)
{
  run_log() << "SpatialBinner<ELEM_TYPE>::validate_layout" << std::endl;
  const WorkFloat inv_two_pi = 1.0 / (2.0 * M_PI);
  int iu[CORE_DIM];
  int flat_zone;
  bool ok = true;
  SpacePoint dc;
  auto& agr = input_settings.get_dim_grids();
  for (int i = 0; i < zone_count_; i++)
  {
    for (int d = 0; d < CORE_DIM; d++)
      dc[d] = zone_centers_(i, d);
    SpacePoint ub = dot(frame_inverse_, (dc - base_point_));
    SpacePoint u;
    using GeometryKind = SpatialBinnerInput::GeometryKind;
    switch (input_settings.get_frame_kind())
    {
    case GeometryKind::ABSOLUTE:
      u = ub;
      break;
    case GeometryKind::TUBE_COORDS:
      u[0] = sqrt(ub[0] * ub[0] + ub[1] * ub[1]);
      u[1] = atan2(ub[1], ub[0]) * inv_two_pi + .5;
      u[2] = ub[2];
      break;
    case GeometryKind::SPHERE_COORDS:
      u[0] = sqrt(ub[0] * ub[0] + ub[1] * ub[1] + ub[2] * ub[2]);
      u[1] = atan2(ub[1], ub[0]) * inv_two_pi + .5;
      u[2] = acos(ub[2] / u[0]) * inv_two_pi * 2.0;
      break;
    default:
      break;
    }
    iu[0]   = bin_index_map_[0][floor((u[0] - agr[0].coord_min) * inv_width_[0])];
    iu[1]   = bin_index_map_[1][floor((u[1] - agr[1].coord_min) * inv_width_[1])];
    iu[2]   = bin_index_map_[2][floor((u[2] - agr[2].coord_min) * inv_width_[2])];
    flat_zone = dm_[0] * iu[0] + dm_[1] * iu[1] + dm_[2] * iu[2];
    if (flat_zone != i)
    {
      run_log() << "  cell mismatch " << i << " " << flat_zone << std::endl;
      ok = false;
    }
  }
  if (!ok)
  {
    run_log() << "  BinnedValueGrid cells do not map onto themselves" << std::endl;
  }
  run_log() << "end BinnedValueGrid<ELEM_TYPE>::validate_layout" << std::endl;
  return ok;
}

template<typename ELEM_TYPE>
std::array<int, 3> BinnedValueGrid<ELEM_TYPE>::locateBinIndexes(const FixedVector<ELEM_TYPE, CORE_DIM>& position)
{
  std::array<int, CORE_DIM> iu;
  SpacePoint u = dot(frame_inverse_, (position - base_point_));

  auto clamped_bin_index = [this](int d, const auto& u) {
    int unclamped_bin = std::floor((u[d] - this->lower_bounds_[d]) * this->inv_width_[d]);
    if (unclamped_bin == bin_index_map_[d].size())
      return unclamped_bin - 1;
    else if (unclamped_bin == -1)
      return 0;
    else
      return unclamped_bin;
  };
  try
  {
    for (int d = 0; d < CORE_DIM; ++d)
      iu[d] = bin_index_map_[d].at(clamped_bin_index(d, u));
  }
  catch (const std::exception& exc)
  {
    std::ostringstream error;
    error << "BinnedValueGrid: position: " << position << " u: " << u + base_point_ << "   u-org: " << u << '\n'
          << "which maps to ";
    for (int d = 0; d < CORE_DIM; ++d)
      error << clamped_bin_index(d, u) << ",  coord_min: " << lower_bounds_[d] << "  coord_max: " << upper_bounds_[d] << "  odu: " << inv_width_[d] << '\n';
    error << "falls outside of the cell, for a period system all particle positions must be in the cell!\n";
    error << "It is very likely you have not set up your space grid correctly.\n";
    std::throw_with_nested(std::runtime_error(error.str()));
  }
  return iu;
}


template class BinnedValueGrid<float>;
template class BinnedValueGrid<double>;
}
