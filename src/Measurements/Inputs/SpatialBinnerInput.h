
#ifndef SIMLIB_SPATIAL_BINNER_INPUT_H
#define SIMLIB_SPATIAL_BINNER_INPUT_H

#include <set>
#include <unordered_map>

#include <ConfigDefs.h>
#include "InputBlock.h"
#include "Measurements/EstimatorSpec.h"
#include "ParseAxisIntervals.hpp"

namespace simlib
{
namespace test_hooks
{
template<typename T>
class DensityProbeTests;
}

class SpatialBinner;

class SpatialBinnerInput
{
public:
  using EstimatorClass = SpatialBinner;
  using WorkFloat     = double;

  enum class GeometryKind
  {
    ABSOLUTE = 0,
    TUBE_COORDS,
    SPHERE_COORDS
  };

  inline static const std::unordered_map<std::string, std::any> enum_name_table{{"coord-cartesian",
                                                                                         GeometryKind::ABSOLUTE},
                                                                                        {"coord-cylindrical",
                                                                                         GeometryKind::TUBE_COORDS},
                                                                                        {"coord-spherical",
                                                                                         GeometryKind::SPHERE_COORDS}};

  using AxisNameSet = std::vector<std::string_view>;
  inline static const AxisNameSet cartesian_axis_names{"x", "y", "z"};
  inline static const AxisNameSet cylindrical_axis_names{"r", "phi", "z"};
  inline static const AxisNameSet spherical_axis_names{"r", "phi", "theta"};
  inline static const std::unordered_map<GeometryKind, AxisNameSet> axis_names_by_geometry{{GeometryKind::ABSOLUTE, cartesian_axis_names},
                                                                               {GeometryKind::TUBE_COORDS, cylindrical_axis_names},
                                                                               {GeometryKind::SPHERE_COORDS, spherical_axis_names}};

  class SpatialBinnerAxisInput
  {
    class SpatialBinnerAxisInputSection : public InputBlock
    {
    public:
      SpatialBinnerAxisInputSection()
      {
        block_name = "axis";
        attributes   = {"label", "bin_counts", "p1", "p2", "scale"};
        strings      = {"label", "p1", "p2"};
        custom_keys = {"bin_counts"}, real_keys = {"scale"};
        required = {"label", "p1"};
      }
      void loadFromStreamCustom(const std::string& node_tag, const std::string& name, std::istringstream& raw_stream) override;
      SpatialBinnerAxisInputSection(const SpatialBinnerAxisInputSection& other_axis_section) = default;
    };

  public:
    SpatialBinnerAxisInput(xmlNodePtr cur);
    SpatialBinnerAxisInput(const SpatialBinnerAxisInput& other_axis) = default;

    static std::any makeAxisSpec(xmlNodePtr cur, std::string& registered_key)
    {
      SpatialBinnerAxisInput new_axis_spec{cur};

      registered_key = "axis";
      return new_axis_spec;
    }

    const SpatialBinnerAxisInputSection& get_section() { return xml_section_; }

    std::string get_axis_name() const { return axis_name_; }
    WorkFloat get_grid_scale() const { return grid_stretch_; }
    std::string get_start_point() const { return p1_; }
    std::string get_end_point() const { return p2_; }
    AxisIntervals<WorkFloat> get_bin_counts() const { return bin_grid_shape_; }

  private:
    SpatialBinnerAxisInputSection xml_section_;
    std::string axis_name_ = "";
    WorkFloat grid_stretch_        = 1.0;
    std::string p1_    = "";
    std::string p2_    = "zero";
    AxisIntervals<WorkFloat> bin_grid_shape_;
  };

  class SpatialBinnerOriginInput
  {
    class SpatialBinnerOriginInputSection : public InputBlock
    {
    public:
      SpatialBinnerOriginInputSection()
      {
        block_name = "origin";
        attributes   = {"p1", "p2", "fraction"};
        required     = {"p1"};
        strings      = {"p1", "p2"};
        real_keys        = {"fraction"};
      }
      SpatialBinnerOriginInputSection(const SpatialBinnerOriginInputSection& other_origin_section) = default;
    };

  public:
    SpatialBinnerOriginInput(xmlNodePtr cur);

    static std::any makeOriginSpec(xmlNodePtr cur, std::string& registered_key)
    {
      SpatialBinnerOriginInput origin_input{cur};
      registered_key = "origin";
      return origin_input;
    }
    const std::string& get_start_point() const { return p1_; }
    const std::string& get_end_point() const { return p2_; }
    WorkFloat get_offset_ratio() const { return offset_ratio_; }
  private:
    SpatialBinnerOriginInputSection xml_section_;
    std::string p1_{"zero"};
    std::string p2_{""};
    WorkFloat offset_ratio_{0.0};
  };

  class SpatialBinnerInputSection : public InputBlock
  {
  public:
    SpatialBinnerInputSection()
    {
      block_name = "SpatialBinner";
      attributes   = {"coord"};
      enum_keys        = {"coord"};
      nested_tags    = {"origin", "axis"};
      multiple     = {"axis"};
      registerNested("origin", SpatialBinnerOriginInput::makeOriginSpec);
      registerNested("axis", SpatialBinnerAxisInput::makeAxisSpec);
    }
    std::any resolveEnumChoice(const std::string& name) const override;
    void validateSectionFields() override;
    SpatialBinnerInputSection(const SpatialBinnerInputSection& parsed_grids) = default;
  };

  SpatialBinnerInput(xmlNodePtr cur);
  SpatialBinnerInput(const SpatialBinnerInput& sgi) = default;

  GeometryKind get_frame_kind() const { return frame_kind_; }
  bool hasWrapAround() const { return !(frame_kind_ == GeometryKind::TUBE_COORDS || frame_kind_ == GeometryKind::SPHERE_COORDS); }
  const std::array<std::string, CORE_DIM>& get_dim_first_ref() const { return axis_start_points_; }
  const std::array<std::string, CORE_DIM>& get_dim_second_ref() const { return axis_end_points_; }

  const std::array<WorkFloat, CORE_DIM>& get_dim_scales() const { return axis_multipliers_; }
  const std::array<std::string, CORE_DIM>& get_dim_labels() const { return axis_names_; }
  const std::array<AxisIntervals<WorkFloat>, CORE_DIM>& get_dim_grids() const { return axis_meshes_; }
  const std::string& get_origin_first_ref() const { return origin_start_point_; }
  const std::string& get_origin_second_ref() const { return origin_end_point_; }
  WorkFloat get_origin_ratio() const { return origin_offset_ratio_; }
  const AxisNameSet& get_axis_name_set() const { return axis_names_by_geometry.at(frame_kind_); }

private:
  void validateAxes(std::vector<std::any>& cell_tensor);
  void validateGrids();

  SpatialBinnerInputSection xml_section_;
  GeometryKind frame_kind_;
  std::string origin_start_point_{"zero"};
  std::string origin_end_point_{""};
  WorkFloat origin_offset_ratio_{0.0};
  std::array<std::string, CORE_DIM> axis_names_;
  std::array<std::string, CORE_DIM> axis_start_points_;
  std::array<std::string, CORE_DIM> axis_end_points_;
  std::array<WorkFloat, CORE_DIM> axis_multipliers_;
  std::array<AxisIntervals<WorkFloat>, CORE_DIM> axis_meshes_;
};

std::any makeSpatialBinnerInput(xmlNodePtr, std::string& registered_key);

}
#endif
