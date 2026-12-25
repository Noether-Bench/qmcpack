#ifndef SIMLIB_KSPACECORRELATORINPUT_H
#define SIMLIB_KSPACECORRELATORINPUT_H

#include "InputBlock.h"

namespace simlib
{

class KSpaceCorrelator;

class KSpaceCorrelatorInput
{
public:
  using EstimatorClass = KSpaceCorrelator;
  using WorkFloat     = MCTraits::FullReal;

  static constexpr std::string_view type_label{"StructureFactor"};
  class KSpaceCorrelatorInputSection : public InputBlock
  {
  public:
    KSpaceCorrelatorInputSection()
    {
      block_name = type_label;
      attributes   = {"name", "emitter", "target", "hdf5", "writerho", "writeionion"};
      strings      = {"name", "emitter", "target"};
      boolean_keys        = {"hdf5", "writerho", "writeionion"};
    }
    void validateSectionFields() override;
  };

  KSpaceCorrelatorInput(xmlNodePtr cur);
  KSpaceCorrelatorInput(const KSpaceCorrelatorInput&) = default;

private:
  KSpaceCorrelatorInputSection xml_section_;

  std::string tally_label_{type_label};
  std::string source_pset_;
  std::string target_pset_;
  bool h5_output_{false};
  bool dump_density_{false};
  bool dump_ion_pairs_{false};

public:
  std::string get_name() const { return tally_label_; }
  std::string get_source_pset() const { return source_pset_; }
  std::string get_target_pset() const { return target_pset_; }
  bool get_h5_output() const { return h5_output_; }
  bool get_dump_density() const { return dump_density_; }
  bool get_dump_ion_pairs() const { return dump_ion_pairs_; }
};
}
#endif
