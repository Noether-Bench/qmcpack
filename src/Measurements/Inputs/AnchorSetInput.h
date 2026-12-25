
#ifndef SIMLIB_ANCHOR_SET_INPUT_H
#define SIMLIB_ANCHOR_SET_INPUT_H

#include <map>
#include <string>
#include <string_view>

#include <ConfigDefs.h>
#include <CoreContainers/FullTensor.h>
#include <CoreContainers/FixedVector.h>
#include "InputBlock.h"

namespace simlib
{
namespace test_hooks
{
template<typename T>
class DensityProbeTests;
}

class SpatialBinner;

class AnchorSetInput
{
public:
  using WorkFloat     = double;
  using EstimatorClass = SpatialBinner;
  using SpacePoint    = FixedVector<WorkFloat, CORE_DIM>;
  using LabeledPoints   = std::map<std::string, SpacePoint>;
  enum class PointFrame
  {
    FRACTIONAL,
    ABSOLUTE
  };

  inline static const std::unordered_map<std::string, std::any> enum_name_table{
      {"coord-unit_cell", PointFrame::FRACTIONAL},
      {"coord-cartesian", PointFrame::ABSOLUTE},
  };

  class AnchorSetInputSection : public InputBlock
  {
  public:
    AnchorSetInputSection()
    {
      block_name = "reference_points";
      enum_keys        = {"coord"};
      attributes   = {"coord"};
      required     = {"coord"};
    }
    std::any resolveEnumChoice(const std::string& name) const override;
    AnchorSetInputSection(const AnchorSetInputSection&) = default;
  };

  AnchorSetInput() = default;

  AnchorSetInput(xmlNodePtr cur);
  AnchorSetInput(const AnchorSetInput& rpi) = default;

  PointFrame get_frame_kind() const { return frame_kind_; }
  const LabeledPoints& anchorPoints() const { return anchor_map_; }

private:
  void readAnchorSetXML(xmlNodePtr cur);
  PointFrame frame_kind_ = PointFrame::FRACTIONAL;
  LabeledPoints anchor_map_;
  AnchorSetInputSection xml_section_;
  static constexpr std::string_view message_context{"AnchorSetInput input: "};
};

std::any makeAnchorSetInput(xmlNodePtr, std::string& registered_key);

extern template bool InputBlock::setIfPresent<AnchorSetInput::PointFrame>(AnchorSetInput::PointFrame& var,
                                                                             const std::string& tag);
}
#endif
