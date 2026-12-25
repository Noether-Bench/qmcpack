#ifndef SIMLIB_KSPACE_OCCUPATION_INPUT_H
#define SIMLIB_KSPACE_OCCUPATION_INPUT_H

#include "InputBlock.h"

namespace simlib
{

class KSpaceOccupation;

class KSpaceOccupationInput
{
public:
  static constexpr std::string_view type_label{"KSpaceOccupation"};

  using EstimatorClass = KSpaceOccupation;
  using WorkFloat     = MCTraits::FullReal;

  class KSpaceOccupationInputSection : public InputBlock
  {
  public:
    KSpaceOccupationInputSection()
    {
      block_name = type_label;
      attributes   = {"name", "draw_total", "max_cutoff", "kmax0", "kmax1", "kmax2"};
      strings      = {"name"};
      integer_keys     = {"draw_total"};
      real_keys        = {"max_cutoff", "kmax0", "kmax1", "kmax2"};
    }
  };

  KSpaceOccupationInput(xmlNodePtr cur);
  KSpaceOccupationInput(const KSpaceOccupationInput&) = default;

private:
  KSpaceOccupationInputSection xml_section_;

  std::string tally_label_{type_label};
  int draw_count_ = 40;
  WorkFloat sphere_cutoff_ = 0.0;
  WorkFloat axis_cutoff0_ = 0.0;
  WorkFloat axis_cutoff1_ = 0.0;
  WorkFloat axis_cutoff2_ = 0.0;

public:
  const std::string& get_name() const { return tally_label_; }
  const int& get_draw_count() const { return draw_count_; }
  const WorkFloat& get_sphere_cutoff() const { return sphere_cutoff_; }
  const WorkFloat& get_axis_cutoff0() const { return axis_cutoff0_; }
  const WorkFloat& get_axis_cutoff1() const { return axis_cutoff1_; }
  const WorkFloat& get_axis_cutoff2() const { return axis_cutoff2_; }
};

}
#endif
