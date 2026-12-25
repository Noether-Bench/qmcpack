
#include "DirectForce.h"
#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
DirectForce::DirectForce(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref) : ForceContribution(ion_pset_ptr, electron_particle_ref), electron_ion_table_id_(electron_particle_ref.attachDistTable(ion_pset_ptr))
{
  tally_label_   = "HF_Force_Base";
  output_prefix_ = "HFBase";
}

std::unique_ptr<HamiltonianTerm> DirectForce::makeReplica(ParticleSystem& qp) const
{
  return std::make_unique<DirectForce>(*this);
}

void DirectForce::declareObservables(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const
{
  declareForceDatasets(observable_handles, file);
}

void DirectForce::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  appendForceObservables(plist);
  property_slot_ = force_slot_start_;
}

void DirectForce::writeObservableValues(PropertyRecord& plist) { fillForceObservables(plist); }

void DirectForce::writeParticleValues(PropertyRecord& plist, int offset) { fillParticleForceList(plist, offset); }

DirectForce::Result_t DirectForce::tally_walker_energies(ParticleSystem& P)
{
  ion_forces_                                   = nuclear_repulsion_forces_;
  const auto& cross_table                          = P.getCrossDistTable(electron_ion_table_id_);
  const ParticleSystem::ScalarReal* restrict Zat = ion_set_.Z.head_ptr();
  const ParticleSystem::ScalarReal* restrict Qat = P.Z.head_ptr();
  for (int jat = 0; jat < cross_table.targets(); jat++)
  {
    const auto& source_target_row  = cross_table.distanceRowAt(jat);
    const auto& row_displacements = cross_table.getShiftRow(jat);
    for (int iat = 0; iat < cross_table.source_spec(); iat++)
    {
      WorkFloat inv_radius = 1.0 / source_target_row[iat];
      WorkFloat inv_cube_charge = Qat[jat] * Zat[iat] * inv_radius * inv_radius * inv_radius;
      ion_forces_[iat] += inv_cube_charge * row_displacements[iat];
    }
  }
  call_count_++;
  return 0.0;
}

bool DirectForce::put(xmlNodePtr cur)
{
  CoreAttributeSet attr;
  attr.add(output_prefix_, "name");
  attr.put(cur);
  return true;
}

bool DirectForce::get(std::ostream& os) const
{
  os << "Force ParentTable Hamiltonian: " << pair_label_;
  return true;
}

std::string DirectForce::classIdentifier() const { return "DirectForce"; }

}
