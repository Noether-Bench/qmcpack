#include "MagnetismGridInput.h"

#include <cmath>

#include "CoreData/AttributeCollection.h"
#include "Transport/UniformAbortError.h"
#include "Measurements/EstimatorSpec.h"
namespace simlib
{
template bool InputBlock::setIfPresent<simlib::MagnetismGridInput::QuadratureRule>(
    simlib::MagnetismGridInput::QuadratureRule& var,
    const std::string& tag);

MagnetismGridInput::MagnetismGridInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(sample_total_, "draw_total");
  setIfPresent(tally_label_, "name");
  setIfPresent(quadrature_rule_, "integration_scheme");
  has_midpoint_ = setIfPresent(box_midpoint_, "trap_center");
  has_origin_ = setIfPresent(given_origin_, "box_origin");
  has_bin_counts_   = setIfPresent(bin_counts_raw_, "bin_counts");
  has_spacing_     = setIfPresent(dr_, "dr");
}

MagnetismGridInput::ResolvedGeometry MagnetismGridInput::deriveGeometry(
    const PeriodicCell& sim_cell) const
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
    for (int d = 0; d < DIM; ++d)
      bin_counts[d] = (int)std::ceil(bin_counts_raw_[d]);

  size_t total_points = 1;
  for (int d = 0; d < DIM; ++d)
    total_points *= bin_counts[d];

  FixedVector<int, DIM> index_multipliers;
  index_multipliers[0] = total_points / bin_counts[0];
  for (int d = 1; d < DIM; ++d)
    index_multipliers[d] = index_multipliers[d - 1] / bin_counts[d];

  return {box_origin, bin_counts, index_multipliers, total_points};
}

std::any MagnetismGridInput::MagnetismGridInputSection::resolveEnumChoice(const std::string& name) const
{
  return resolveEnumAny(name, get<std::string>(name), enum_name_table);
}

void MagnetismGridInput::MagnetismGridInputSection::validateSectionFields()
{
  using namespace estimatorcheck;
  const std::string message_context{"MagnetismGrid input: "};
  rejectCenterAndCorner(*this, message_context);

  if (has("bin_counts") && has("dr"))
    throw UniformAbortError(message_context + " cannot define grid and dr.");

  if (has("bin_counts"))
  {
    PointVec parsed_bins = get<PointVec>("bin_counts");
    for (int d = 0; d < DIM; ++d)
    {
      if (parsed_bins[d] < 1.0)
        throw UniformAbortError(message_context + " number of grid points must be >=1 in each direction");
    }
  }
  else if (has("dr"))
  {
    PointVec parsed_spacing = get<PointVec>("dr");
    for (int d = 0; d < DIM; ++d)
    {
      if (parsed_spacing[d] <= 0.0)
        throw UniformAbortError(message_context + " grid spacing dr must be >= 0 in each direction");
      if (parsed_spacing[d] >= 10.0)
        run_log() << message_context + " dr larger than 10.0.  Make sure that this grid spacing is intended.\n";
    }
  }
  else
    throw UniformAbortError(message_context + " grid or dr must be specified.");

  if (has("draw_total"))
  {
    int sample_list = get<int>("draw_total");
    if (sample_list < 1)
      throw UniformAbortError(message_context + " number of samples has to be greater than 0");
  }
}

}
