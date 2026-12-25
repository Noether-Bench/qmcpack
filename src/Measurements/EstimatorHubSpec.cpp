
#include "EstimatorHubSpec.h"
#include "EstimatorInputBundle.h"
#include <algorithm>
#include <variant>
#include "Inputs/MagnetismGridInput.h"
#include "StringHelpers.hpp"
#include "Inputs/PairDistributionInput.h"

namespace simlib
{
EstimatorHubSpec::EstimatorHubSpec(xmlNodePtr cur) { loadFromXmlNode(cur); }

EstimatorHubSpec::EstimatorHubSpec(std::initializer_list<EstimatorHubSpec> hub_spec_list)
{
  size_t general_spec_offset        = 0;
  size_t single_spec_offset = 0;
  for (const EstimatorHubSpec& emi : hub_spec_list)
  {
    general_spec_offset += emi.general_specs_.size();
    single_spec_offset += emi.single_specs_.size();
  }
  general_specs_.resize(general_spec_offset);
  single_specs_.resize(single_spec_offset);

  general_spec_offset        = 0;
  single_spec_offset = 0;
  for (const EstimatorHubSpec& emi : hub_spec_list)
  {
    if (!emi.general_specs_.empty())
    {
      std::copy(emi.general_specs_.begin(), emi.general_specs_.end(), general_specs_.begin() + general_spec_offset);
      general_spec_offset += emi.general_specs_.size();
    }
    if (!emi.single_specs_.empty())
    {
      std::copy(emi.single_specs_.begin(), emi.single_specs_.end(), single_specs_.begin() + single_spec_offset);
      single_spec_offset += emi.single_specs_.size();
    }
  }
}

void EstimatorHubSpec::loadFromXmlNode(xmlNodePtr cur)
{
  const std::string message_context{"EstimatorManager input:"};
  std::string cur_name{lowercaseCopy(xmlStrToChars(cur->name))};
  xmlNodePtr child;
  if (cur_name == "measurements")
    child = cur->xmlChildrenNode;
  else
    child = cur;
  while (child != nullptr)
  {
    std::string cname{lowercaseCopy(xmlStrToChars(child->name))};
    if (cname == "built_est")
    {
      std::string atype(lowercaseCopy(readAttrString(child, "type")));
      std::string attribute_name(lowercaseCopy(readAttrString(child, "name")));
      if (atype.empty() && !attribute_name.empty())
        atype = attribute_name;
      if (attribute_name.empty() && !atype.empty())
        attribute_name = atype;
      if (atype == "localenergy" || atype == "elocal")
        appendSingleEstimatorSpec<EnergyTallyInput>(child);
      else if (atype == "cslocalenergy")
      {
        appendSingleEstimatorSpec<CorrSamplingEnergyTallyInput>(child);
        run_warning() << "CSLocalEnergyEstimator support is at best experimental with batched drivers" << std::endl;
      }
      else if (atype == "rmc")
      {
        appendSingleEstimatorSpec<ReptationEnergyTallyInput>(child);
        run_warning() << "ReptationEnergyTally support is at best experimental with batched drivers" << std::endl;
      }
      else
      {
        using AppendFn = void (EstimatorHubSpec::*)(xmlNodePtr);
        const std::pair<std::string, AppendFn> grid_estimators[] = {
            {lowercaseCopy(SpatialDensityGridInput::type_label), &EstimatorHubSpec::appendEstimatorSpec<SpatialDensityGridInput>},
            {lowercaseCopy(SpinGridInput::type_label), &EstimatorHubSpec::appendEstimatorSpec<SpinGridInput>},
            {lowercaseCopy(KSpaceOccupationInput::type_label), &EstimatorHubSpec::appendEstimatorSpec<KSpaceOccupationInput>},
            {lowercaseCopy(OverlapRefreshTallyInput::type_label),
             &EstimatorHubSpec::appendEstimatorSpec<OverlapRefreshTallyInput>},
            {lowercaseCopy(ParticleEnergyRecorderInput::type_label),
             &EstimatorHubSpec::appendEstimatorSpec<ParticleEnergyRecorderInput>},
            {lowercaseCopy(MagnetismGridInput::type_label), &EstimatorHubSpec::appendEstimatorSpec<MagnetismGridInput>},
            {lowercaseCopy(RegionEnergyTallyInput::type_label), &EstimatorHubSpec::appendEstimatorSpec<RegionEnergyTallyInput>},
            {"structurefactor", &EstimatorHubSpec::appendEstimatorSpec<KSpaceCorrelatorInput>},
            {lowercaseCopy(PairDistributionInput::type_label), &EstimatorHubSpec::appendEstimatorSpec<PairDistributionInput>},
        };
        const auto match = std::find_if(std::begin(grid_estimators), std::end(grid_estimators),
                                        [&atype](const auto& entry) { return entry.first == atype; });
        if (match == std::end(grid_estimators))
          throw UniformAbortError(message_context + "unparsable <built_est> node, name: " + attribute_name + " type: " +
                                  atype + " in Measurements input.");
        (this->*(match->second))(child);
      }
    }
    else if (cname != "text")
    {
      std::string atype(lowercaseCopy(readAttrString(child, "type")));
      std::string attribute_name(lowercaseCopy(readAttrString(child, "name")));
      throw UniformAbortError(message_context + "<measurements> can only contain <built_est> nodes");
    }

    if (cur_name == "measurements")
      child = child->next;
    else
    {
      run_summary() << "<built_est> nodes not contained in <measurements>...</measurements> is a deprecated input xml idiom"
                    << std::endl;
      break;
    }
  }
}

template<typename T>
std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType() const
{
  std::vector<int> matching_indexes;
  for (int i = 0; i < general_specs_.size(); ++i)
  {
    if (std::holds_alternative<T>(general_specs_[i]))
      matching_indexes.push_back(i);
  }
  return matching_indexes;
}


void EstimatorHubSpec::append(const EstimatorSpec& ei) { general_specs_.emplace_back(ei); }
void EstimatorHubSpec::append(const SingleEstimatorSpec& sei) { single_specs_.emplace_back(sei); }

template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<RegionEnergyTallyInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<SpinGridInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<KSpaceOccupationInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<SpatialDensityGridInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<OverlapRefreshTallyInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<MagnetismGridInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<ParticleEnergyRecorderInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<KSpaceCorrelatorInput>() const;
template std::vector<int> EstimatorHubSpec::getGeneralSpecIndexesByType<PairDistributionInput>() const;


}
