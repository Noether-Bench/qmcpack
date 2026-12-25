
#include "SpatialBinnerInput.h"

#include <sstream>
#include <vector>

#include "Measurements/EstimatorSpec.h"
#include "Transport/UniformAbortError.h"

namespace simlib
{

SpatialBinnerInput::SpatialBinnerAxisInput::SpatialBinnerAxisInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(axis_name_, "label");
  setIfPresent(bin_grid_shape_, "bin_counts");
  setIfPresent(p1_, "p1");
  setIfPresent(p2_, "p2");
  setIfPresent(grid_stretch_, "scale");
}

void SpatialBinnerInput::SpatialBinnerAxisInput::SpatialBinnerAxisInputSection::loadFromStreamCustom(const std::string& node_tag,
                                                                                        const std::string& name,
                                                                                        std::istringstream& raw_stream)
{
  if (name == "bin_counts")
  {
    try
    {
      stored_values_[name] = parseAxisIntervals<WorkFloat>(raw_stream);
    }
    catch (const UniformAbortError& uce)
    {
      std::ostringstream msg;
      msg << "SpatialBinnerAxisInputSection failed in custom stream handler with: " << uce.what()
          << " a summary of the current read_arguments progress should be found above\n";
      print_report();
      throw UniformAbortError(msg.str());
    }
  }
  else
    throw std::runtime_error("bad name passed or custom parseStreamInput not implemented in derived class.");
}

SpatialBinnerInput::SpatialBinnerOriginInput::SpatialBinnerOriginInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(p1_, "p1");
  setIfPresent(p2_, "p2");
  setIfPresent(offset_ratio_, "fraction");
}

SpatialBinnerInput::SpatialBinnerInput(xmlNodePtr cur)
{
  xml_section_.loadFromXmlNode(cur);
  auto setIfPresent = LAMBDA_assignIfPresent;
  setIfPresent(frame_kind_, "coord");

  auto cell_tensor = xml_section_.get<std::vector<std::any>>("axis");
  validateAxes(cell_tensor);
  for (int d = 0; d < CORE_DIM; d++)
  {
    auto* axis_spec_ptr = std::any_cast<SpatialBinnerAxisInput>(&cell_tensor[d]);
    axis_names_[d]  = axis_spec_ptr->get_axis_name();
    axis_start_points_[d]     = axis_spec_ptr->get_start_point();
    axis_end_points_[d]     = axis_spec_ptr->get_end_point();
    axis_meshes_[d]   = axis_spec_ptr->get_bin_counts();
    axis_multipliers_[d]  = axis_spec_ptr->get_grid_scale();
  }
  validateGrids();
  if (xml_section_.has("origin"))
  {
    auto origin_input = xml_section_.get<SpatialBinnerOriginInput>("origin");
    origin_start_point_             = origin_input.get_start_point();
    origin_end_point_             = origin_input.get_end_point();
    origin_offset_ratio_       = origin_input.get_offset_ratio();
  }
}

void SpatialBinnerInput::validateAxes(std::vector<std::any>& cell_tensor)
{
  auto& allowed_axis_names = axis_names_by_geometry.at(frame_kind_);
  for (auto& axis : cell_tensor)
  {
    auto* axis_spec_ptr       = std::any_cast<SpatialBinnerAxisInput>(&axis);
    std::string axis_name = axis_spec_ptr->get_section().template get<std::string>("label");
    auto result            = std::find(std::begin(allowed_axis_names), std::end(allowed_axis_names), axis_name);
    if (result == std::end(allowed_axis_names))
      throw UniformAbortError(axis_name + " is not a valid label for coord form " +
                                    xml_section_.get<std::string>("coord"));
  }
}

void SpatialBinnerInput::validateGrids()
{
  for (int d = 0; d < CORE_DIM; d++)
  {
    if (axis_names_[d] == "r" || axis_names_[d] == "phi" || axis_names_[d] == "theta")
    {
      if (axis_meshes_[d].coord_min < 0.0 || axis_meshes_[d].coord_max > 1.0)
      {
        std::ostringstream error;
        error << " grid values for " << axis_names_[d] << " must fall in [0,1]" << std::endl;
        error << " interval provided: [" << axis_meshes_[d].coord_min << "," << axis_meshes_[d].coord_max << "]" << std::endl;
        throw UniformAbortError(error.str());
      }
    }
    else if (axis_meshes_[d].coord_min < -1.0 || axis_meshes_[d].coord_max > 1.0)
    {
      std::ostringstream error;
      error << "  grid values for " << axis_names_[d] << " must fall in [-1,1]" << std::endl;
      error << "  interval provided: [" << axis_meshes_[d].coord_min << "," << axis_meshes_[d].coord_max << "]" << std::endl;
      throw UniformAbortError(error.str());
    }
  }
}


std::any SpatialBinnerInput::SpatialBinnerInputSection::resolveEnumChoice(const std::string& name) const
{
  return resolveEnumAny(name, get<std::string>(name), enum_name_table);
}

std::any makeSpatialBinnerInput(xmlNodePtr cur, std::string& registered_key)
{
  SpatialBinnerInput sgi{cur};
  registered_key = "spatialbinner";
  return sgi;
}

void SpatialBinnerInput::SpatialBinnerInputSection::validateSectionFields()
{
  auto cell_tensor = std::any_cast<std::vector<std::any>>(stored_values_["axis"]);
  static_assert(std::is_same<decltype(cell_tensor), std::vector<std::any>>::value);
  auto num_axes_given = cell_tensor.size();
  if (num_axes_given != CORE_DIM)
  {
    std::ostringstream error;
    error << "SpatialBinner input must contain " << CORE_DIM << " cell_tensor, " << num_axes_given << " found!";
    throw UniformAbortError(error.str());
  }
}

}
