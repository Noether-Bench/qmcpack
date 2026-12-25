#ifndef SIMLIB_PAIRDISTRIBUTIONINPUT_H
#define SIMLIB_PAIRDISTRIBUTIONINPUT_H

#include "InputBlock.h"

namespace simlib
{

class PairDistributionEstimator;

class PairDistributionInput
{
public:
  using EstimatorClass = PairDistributionEstimator;
  using WorkFloat     = MCTraits::FullReal;

  static constexpr std::string_view type_label{"PairCorrelation"};
  class PairDistributionInputSection : public InputBlock
  {
  public:
    PairDistributionInputSection()
    {
      block_name            = type_label;
      block_name_aliases = {"pair_corr"};
      attributes              = {"name", "histogram_bins", "outermost_radius", "dr", "source_spec"};
      strings                 = {"name"};
      string_list_keys           = {"source_spec"};
      real_keys                   = {"dr", "outermost_radius"};
      integer_keys                = {"histogram_bins"};
    }
  };

  PairDistributionInput(xmlNodePtr);

private:
  PairDistributionInputSection xml_section_;

  std::string tally_label_{type_label};
  std::vector<std::string> source_names_;
  WorkFloat max_radius_{10};
  bool max_radius_given_{false};
  WorkFloat bin_width_{0.5};
  bool bin_width_given_{false};
  int requested_bin_count_{20};
  bool bin_count_given_{false};

public:
  std::string get_name() const { return tally_label_; }
  const std::vector<std::string>& get_source_names() const { return source_names_; }
  WorkFloat get_max_radius() const { return max_radius_; }
  WorkFloat get_bin_width() const { return bin_width_; }
  int get_bin_count() const { return requested_bin_count_; }
  bool is_max_radius_given() const { return max_radius_given_; }
  bool is_bin_width_given() const { return bin_width_given_; };
  bool is_bin_count_given() const { return bin_count_given_; };
};

}
#endif
