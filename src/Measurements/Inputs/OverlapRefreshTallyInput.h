#ifndef SIMLIB_OVERLAPREFRESHTALLYINPUT_H
#define SIMLIB_OVERLAPREFRESHTALLYINPUT_H

#include "InputBlock.h"

namespace simlib
{

class OverlapRefreshTally;

class OverlapRefreshTallyInput
{
public:
  static constexpr std::string_view type_label{"OverlapRefreshTally"};

  using EstimatorClass = OverlapRefreshTally;
  using WorkFloat     = MCTraits::WorkFloatType;

  class OverlapRefreshTallyInputSection : public InputBlock
  {
  public:
    OverlapRefreshTallyInputSection()
    {
      block_name   = type_label;
      attributes     = {"name", "param_deriv"};
      strings        = {"name"};
      boolean_keys          = {"param_deriv"};
      fallback_values = {{"param_deriv", false}};
    }
  };

  std::string get_name() const { return tally_label_; }

  OverlapRefreshTallyInput(xmlNodePtr cur);
  OverlapRefreshTallyInput(const OverlapRefreshTallyInput&) = default;

  OverlapRefreshTallyInputSection xml_section_;

private:
  std::string tally_label_{type_label};
};

}
#endif
