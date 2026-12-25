
#ifndef SIMLIB_SCALAR_ESTIMATOR_INPUTS_H
#define SIMLIB_SCALAR_ESTIMATOR_INPUTS_H

#include "Inputs/InputBlock.h"


namespace simlib
{

class EnergyScalarEstimator;

class EnergyTallyInput
{
  class EnergyTallyInputSection : public InputBlock
  {
  public:
    EnergyTallyInputSection()
    {
      block_name = "LocalEnergy";
      block_name_aliases = {"elocal"};
      attributes   = {"name", "type", "hdf5"};
      boolean_keys        = {"hdf5"};
      strings      = {"name", "type"};
    };
  };

public:
  using EstimatorClass = EnergyScalarEstimator;
  EnergyTallyInput() = default;
  EnergyTallyInput(xmlNodePtr cur);
  bool hdf5_enabled() const { return emit_h5_; }
  const std::string& get_name() const { return tally_label_; }
  const std::string& get_type() const { return tally_kind_; }

private:
  std::string tally_label_;
  std::string tally_kind_ = "LocalEnergy";
  EnergyTallyInputSection xml_section_;
  bool emit_h5_ = true;
};

struct CorrSamplingEnergyTally;

class CorrSamplingEnergyTallyInput
{
  class CorrSamplingEnergyTallyInputSection : public InputBlock
  {
  public:
    CorrSamplingEnergyTallyInputSection()
    {
      block_name = "CSLocalEnergy";
      attributes   = {"name", "npsi", "type"};
      integer_keys     = {"npsi"};
      strings      = {"name", "type"};
    }
  };

public:
  using EstimatorClass = CorrSamplingEnergyTally;
  CorrSamplingEnergyTallyInput() = default;
  CorrSamplingEnergyTallyInput(xmlNodePtr cur);
  int get_trial_wf_count() const { return trial_wf_count_; }
  const std::string& get_name() const { return tally_label_; }
  const std::string& get_type() const { return tally_kind_; }

private:
  std::string tally_label_;
  std::string tally_kind_ = "CSLocalEnergy";
  CorrSamplingEnergyTallyInputSection xml_section_;
  int trial_wf_count_ = 1;
};

class ReptationEnergyTally;

class ReptationEnergyTallyInput
{
  class ReptationEnergyTallyInputSection : public InputBlock
  {
  public:
    ReptationEnergyTallyInputSection()
    {
      block_name = "RMCLocalEnergy";
      block_name_aliases = {"rmc"};      
      attributes   = {"name", "nobs", "type"};
      integer_keys     = {"nobs"};
      strings      = {"name", "type"};
    }
  };

public:
  using EstimatorClass = ReptationEnergyTally;

  ReptationEnergyTallyInput() = default;
  ReptationEnergyTallyInput(xmlNodePtr cur);
  int get_observable_count() const { return observable_count_; }
  const std::string& get_name() const { return tally_label_; }
  const std::string& get_type() const { return tally_kind_; }

private:
  std::string tally_label_;
  std::string tally_kind_ = "RMCLocalEnergy";
  ReptationEnergyTallyInputSection xml_section_;
  int observable_count_ = 1;
};

}

#endif
