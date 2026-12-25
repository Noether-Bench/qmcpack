
#include "text_helpers.h"
#include "Measurements/EstimatorSpec.h"
#include "SpatialDensityGridInput.h"

namespace simlib
{

template bool InputBlock::setIfPresent<simlib::SpatialDensityGridInput::QuadratureRule>(
    simlib::SpatialDensityGridInput::QuadratureRule& var,
    const std::string& tag);


SpatialDensityGridInput::SpatialDensityGridInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(tally_label_, "name");
  setIfPresent(drift_enabled_, "drift_enabled");
  setIfPresent(is_normalized_, "apply_norm");
  setIfPresent(normalize_by_volume_, "volume_normed");
  setIfPresent(record_statistics_, "rstats");
  setIfPresent(report_acceptance_ratio_, "acceptance_ratio");
  setIfPresent(quadrature_rule_, "integration_scheme");
  setIfPresent(eval_strategy_, "evaluation_mode");
  setIfPresent(grid_stretch_, "scale");
  center_given_ = setIfPresent(box_midpoint_, "trap_center");
  corner_given_ = setIfPresent(given_origin_, "box_origin");
  setIfPresent(step_size_, "diffusion_dt");
  setIfPresent(anchor_map_, "anchor_points");
  setIfPresent(draw_count_, "draw_total");
  setIfPresent(burn_in_samples_, "warmup");
  setIfPresent(basis_names_, "cubic_weights");
}

void SpatialDensityGridInput::SpatialDensityGridInputSection::validateSectionFields()
{
  using namespace estimatorcheck;
  const std::string message_context{"BasisDensityEstimator input: "};
  rejectCenterAndCorner(*this, message_context);
  if (has("warmup") && get<int>("warmup") < 0)
    throw UniformAbortError(message_context + "warmup must be non-negative");
  if (has("scale"))
  {
    WorkFloat scale = get<WorkFloat>("scale");
    if (scale > 1.0 + 1e-10)
      throw UniformAbortError(message_context + "scale must be less than one");
    if (scale < 0.0 - 1e-10)
      throw UniformAbortError(message_context + "scale must be greater than zero");
  }
  std::vector<std::string> basis_orbital_names = get<std::vector<std::string>>("cubic_weights");
  if (basis_orbital_names.size() == 0 || basis_orbital_names[0].size() == 0)
    throw UniformAbortError(message_context + "basis must have at least one orbitalset");
  if (get<std::string>("integration_scheme") != "charge_density" && has("acceptance_ratio") &&
      get<bool>("acceptance_ratio") == true)
    throw UniformAbortError(message_context + "acceptance_ratio can only be true for density integration_scheme");
  if (get<std::string>("integration_scheme") == "equispaced_grid" && has("draw_total"))
    throw UniformAbortError(message_context +
                                  "samples are set from points for equispaced_grid integration_scheme and are invalid input");
}

std::any SpatialDensityGridInput::SpatialDensityGridInputSection::resolveEnumChoice(const std::string& name) const
{
  return resolveEnumAny(name, get<std::string>(name), enum_name_table);
}

}
