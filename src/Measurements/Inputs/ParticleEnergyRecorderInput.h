
#ifndef SIMLIB_PARTICLE_ENERGY_RECORDER_INPUT_H
#define SIMLIB_PARTICLE_ENERGY_RECORDER_INPUT_H

#include "ConfigDefs.h"
#include "InputBlock.h"
#include "Measurements/MeasureBase.h"

namespace simlib
{
class ParticleEnergyRecorder;
class ParticleEnergyRecorderInput
{
public:
  static constexpr std::string_view type_label{"ParticleEnergyRecorder"};

  using EstimatorClass = ParticleEnergyRecorder;
  using WorkFloat     = MCTraits::WorkFloatType;

  class ParticleEnergyRecorderInputSection : public InputBlock
  {
  public:
    ParticleEnergyRecorderInputSection()
    {
      block_name = type_label;
      attributes   = {"to_stdout", "name"};
      boolean_keys        = {"to_stdout"};
      strings      = {"name"};
    }
    ParticleEnergyRecorderInputSection(const ParticleEnergyRecorderInputSection& other) = default;
  };
  ParticleEnergyRecorderInput(const ParticleEnergyRecorderInput& other) = default;
  ParticleEnergyRecorderInput(xmlNodePtr cur);

  ParticleEnergyRecorderInput() = default;

  const std::string& get_name() const { return tally_label_; }
  bool get_echo_enabled() const { return echo_to_console_; }

private:
  ParticleEnergyRecorderInputSection xml_section_;
  std::string tally_label_{type_label};
  bool echo_to_console_ = false;
};
}
#endif
