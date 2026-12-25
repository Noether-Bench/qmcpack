
#ifndef SIMLIB_ESTIMATORHUBSPEC_H
#define SIMLIB_ESTIMATORHUBSPEC_H

#include "Inputs/PairDistributionInput.h"
#include <vector>
#include <variant>
#include <libxml/tree.h>

namespace simlib
{

namespace test_hooks
{
class EstimatorHubSpecTests;
}

class RegionEnergyTallyInput;
class SpinGridInput;
class KSpaceOccupationInput;
class SpatialDensityGridInput;
class OverlapRefreshTallyInput;
class MagnetismGridInput;
class ParticleEnergyRecorderInput;
class KSpaceCorrelatorInput;
class PairDistributionInput;

using EstimatorSpec = std::variant<std::monostate,
                                    KSpaceOccupationInput,
                                    SpinGridInput,
                                    SpatialDensityGridInput,
                                    OverlapRefreshTallyInput,
                                    MagnetismGridInput,
                                    ParticleEnergyRecorderInput,
                                    RegionEnergyTallyInput,
                                    KSpaceCorrelatorInput,
                                    PairDistributionInput>;

using EstimatorSpecs = std::vector<EstimatorSpec>;

class EnergyTallyInput;
class CorrSamplingEnergyTallyInput;
class ReptationEnergyTallyInput;
using SingleEstimatorSpec  = std::variant<std::monostate, EnergyTallyInput, CorrSamplingEnergyTallyInput, ReptationEnergyTallyInput>;
using SingleEstimatorSpecs = std::vector<SingleEstimatorSpec>;

class EstimatorHubSpec
{
public:
  EstimatorHubSpec()                                            = default;
  EstimatorHubSpec(const EstimatorHubSpec& emi)            = default;
  EstimatorHubSpec(EstimatorHubSpec&& emi)                 = default;
  EstimatorHubSpec& operator=(const EstimatorHubSpec& emi) = default;
  EstimatorHubSpec& operator=(EstimatorHubSpec&& emi)      = default;
  EstimatorHubSpec(std::initializer_list<EstimatorHubSpec> hub_spec_list);
  EstimatorHubSpec(xmlNodePtr cur);
  EstimatorSpecs& get_general_specs() { return general_specs_; }
  SingleEstimatorSpecs& get_single_specs() { return single_specs_; }

  void loadFromXmlNode(xmlNodePtr cur);

  void append(const EstimatorSpec& ei);
  void append(const SingleEstimatorSpec& sei);

  template<typename T>
  std::vector<int> getGeneralSpecIndexesByType() const;

private:
  EstimatorSpecs general_specs_;
  SingleEstimatorSpecs single_specs_;

  template<typename T>
  void appendEstimatorSpec(xmlNodePtr node)
  {
    general_specs_.emplace_back(std::in_place_type<T>, node);
  }

  template<typename T>
  void appendSingleEstimatorSpec(xmlNodePtr node)
  {
    single_specs_.emplace_back(std::in_place_type<T>, node);
  }

  friend class test_hooks::EstimatorHubSpecTests;
};

extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<RegionEnergyTallyInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<SpinGridInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<KSpaceOccupationInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<SpatialDensityGridInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<OverlapRefreshTallyInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<MagnetismGridInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<ParticleEnergyRecorderInput>()
    const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<KSpaceCorrelatorInput>() const;
extern template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<PairDistributionInput>() const;

}

#endif
