
#include "GroupKineticTally.h"
#include "MCHamiltonians/KineticLaplacians.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
GroupKineticTally::GroupKineticTally(ParticleSystem& P) : target_set(P), collectables_enabled(false)
{
  SpeciesRegistry& species_registry(P.speciesRegistry());
  int mass_slot = species_registry.lookupAttribute("mass_unit_set");

  species_tally = species_registry.size();
  run_log() << "GroupKineticTally is tracking " << species_tally << " species_info." << std::endl;

  group_kinetic.resize(species_tally);
  kinetic_prefactors.resize(species_tally);
  species_label_strings.resize(species_tally);
  for (int spec_index = 0; spec_index < species_tally; spec_index++)
  {
    species_label_strings[spec_index]     = species_registry.speciesLabelList[spec_index];
    WorkFloatType mass_unit_set            = species_registry(mass_slot, spec_index);
    kinetic_prefactors[spec_index] = -1. / (2. * mass_unit_set);
    run_log() << "  " << species_label_strings[spec_index] << " mass_unit_set = " << mass_unit_set << std::endl;
  }
};

std::unique_ptr<HamiltonianTerm> GroupKineticTally::makeReplica(ParticleSystem& qp) const
{
  return std::make_unique<GroupKineticTally>(*this);
}

bool GroupKineticTally::put(xmlNodePtr cur)
{
  CoreAttributeSet attrib;
  std::string h5_switch = "no";
  attrib.add(h5_switch, "hdf5");
  attrib.put(cur);

  if (h5_switch == "yes")
    collectables_enabled = true;
  else if (h5_switch == "no")
    collectables_enabled = false;
  else
    RUN_ABORT("GroupKineticTally::put() - Please choose \"yes\" or \"no\" for hdf5 flag");

  if (collectables_enabled)
  {
    move_scheme_.set(ACCUMULATE_BIT, 1);
  }
  return true;
}

bool GroupKineticTally::get(std::ostream& os) const
{
  os << "GroupKineticTally: " << tally_label_;
  return true;
}

void GroupKineticTally::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = plist.size();
  for (int spec_index = 0; spec_index < species_tally; spec_index++)
  {
    plist.add(tally_label_ + "_" + species_label_strings[spec_index]);
  }
  if (collectables_enabled)
  {
    collectable_base_index = estimator_buffer.size();
    std::vector<WorkFloatType> tmp(species_tally);
    estimator_buffer.add(tmp.begin(), tmp.end());
  }
}

void GroupKineticTally::declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const
{
  if (!collectables_enabled)
    return;

  std::vector<int> ndim(1, species_tally);
  obs_schema.emplace_back(h5io_group_path{tally_label_});
  auto& h5o = obs_schema.back();
  h5o.set_shape(ndim, collectable_base_index);
}

void GroupKineticTally::writeObservableValues(PropertyRecord& plist)
{
  copy(group_kinetic.begin(), group_kinetic.end(), plist.begin() + property_slot_);
}

GroupKineticTally::Result_t GroupKineticTally::tally_walker_energies(ParticleSystem& P)
{
  std::fill(group_kinetic.begin(), group_kinetic.end(), 0.0);
  WorkFloatType wgt = bound_walker_->BranchWeight;

  for (int iat = 0; iat < P.particleCount(); iat++)
  {
    int spec_index           = P.SpeciesIndex[iat];
    WorkFloatType local_kinetic = kinetic_prefactors[spec_index] * lap_term(P.G[iat], P.L[iat]);
    if (collectables_enabled)
    {
      P.CollectedValues[collectable_base_index + spec_index] += local_kinetic * wgt;
    }
    group_kinetic[spec_index] += local_kinetic;
  }

  stored_value_ = 0.0;
  return stored_value_;
}

}
