#include "SpinGridInput.h"

#include <cmath>
#include <limits>

#include "Measurements/EstimatorSpec.h"
#include <CPU/math.hpp>

namespace simlib
{

SpinGridInput::SpinGridInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;

  setIfPresent(tally_label_, "name");
  setIfPresent(dump_results_enabled_, "print_report");
  setIfPresent(compact_storage_, "save_memory");
  setIfPresent(wrapping_, "folding");
  has_spacing_     = setIfPresent(dr_, "dr");
  has_origin_ = setIfPresent(given_origin_, "box_origin");
  has_midpoint_ = setIfPresent(box_midpoint_, "trap_center");

  PointVec grid_spec;
  has_bin_counts_ = setIfPresent(grid_spec, "bin_counts");
  if (has_bin_counts_)
    for (int d = 0; d < DIM; ++d)
      bin_grid_shape_[d] = static_cast<int>(grid_spec[d]);

  have_region_lattice_ = xml_section_.has("unit_cell");
  if (have_region_lattice_)
  {
    const std::vector<WorkFloat> cell_entries = xml_section_.get<std::vector<WorkFloat>>("unit_cell");
    FullTensor<WorkFloat, DIM> cell_tensor;
    for (int i = 0; i < DIM; ++i)
      for (int j = 0; j < DIM; ++j)
        cell_tensor(i, j) = cell_entries[i * DIM + j];
    region_lattice_.set(cell_tensor);
  }
}

void SpinGridInput::SpinGridInputSection::validateSectionFields()
{
  using namespace estimatorcheck;
  const std::string message_context{"SpinGridMeasure input: "};

  rejectCenterAndCorner(*this, message_context);

  if (has("dr") && has("bin_counts"))
    throw UniformAbortError(message_context + "dr and grid are provided, this is ambiguous");
  if (!has("dr") && !has("bin_counts"))
    throw UniformAbortError(message_context + "must provide dr or grid");

  if (has("bin_counts"))
    for (WorkFloat count : get<PointVec>("bin_counts"))
      if (!simlib::isfinite(count) || count < 1 || count > std::numeric_limits<int>::max() ||
          count != std::trunc(count))
        throw UniformAbortError(message_context + "grid dimensions must be positive integers in the range of int");

  if (has("folding") && get<bool>("folding") && !has("unit_cell"))
    throw UniformAbortError(message_context + "folding requires an explicitly defined cell");

  if (has("unit_cell"))
  {
    const std::vector<WorkFloat>& cell_entries = get<std::vector<WorkFloat>>("unit_cell");
    if (cell_entries.size() != DIM * DIM)
      throw UniformAbortError(message_context + "cell must contain a " + std::to_string(DIM) + " by " +
                                    std::to_string(DIM) + " full_matrix");

    FullTensor<WorkFloat, DIM> cell_tensor;
    for (int i = 0; i < DIM; ++i)
      for (int j = 0; j < DIM; ++j)
        cell_tensor(i, j) = cell_entries[i * DIM + j];
    const WorkFloat cell_jacobian = det(cell_tensor);
    if (!simlib::isfinite(cell_jacobian) || cell_jacobian == 0.0)
      throw UniformAbortError(message_context + "cell must have a finite, nonzero volume");

    if (!has("box_origin") && !has("trap_center"))
      throw UniformAbortError(message_context + "must provide corner or center with explicitly defined cell");
  }
}

SpinGridInput::ResolvedGeometry SpinGridInput::deriveGeometry(const PeriodicCell& sim_cell) const
{
  PointVec box_origin = 0.0;
  if (has_midpoint_)
    box_origin = box_midpoint_ - sim_cell.cell_center;
  else if (has_origin_)
    box_origin = given_origin_;

  FixedVector<int, DIM> bin_counts;
  if (has_spacing_)
    for (int d = 0; d < DIM; ++d)
      bin_counts[d] = (int)std::ceil(std::sqrt(dot(sim_cell.Rv[d], sim_cell.Rv[d])) / dr_[d]);
  else if (has_bin_counts_)
    bin_counts = bin_grid_shape_;

  size_t total_points = 1;
  for (int d = 0; d < DIM; ++d)
    total_points *= bin_counts[d];

  FixedVector<int, DIM> index_multipliers;
  index_multipliers[0] = total_points / bin_counts[0];
  for (int d = 1; d < DIM; ++d)
    index_multipliers[d] = index_multipliers[d - 1] / bin_counts[d];

  return {box_origin, {bin_counts, index_multipliers, total_points}};
}

}
