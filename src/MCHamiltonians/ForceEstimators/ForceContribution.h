

#ifndef SIMLIB_FORCE_CONTRIBUTION_HAMILTONIAN_H
#define SIMLIB_FORCE_CONTRIBUTION_HAMILTONIAN_H
#include "MCHamiltonians/ObservableWriter.h"
#include "SpatialSets/ParticleSystem.h"

namespace simlib
{
class ForceContribution
{
public:
  using WorkFloat = MCTraits::WorkFloatType;

  inline WorkFloat g(WorkFloat r)
  {
    if (r > cut_radius_)
      return 1.0;
    WorkFloat sum      = 0.0;
    WorkFloat radius_power = r;
    for (int i = 0; i < m_; i++)
      radius_power *= r;
    for (int k = 0; k < ck_.size(); k++)
    {
      sum += ck_[k] * radius_power;
      radius_power *= r;
    }
    return sum;
  }

  void initRadialBasis(WorkFloat cut_radius, int m, int numBasis);

  ForceContribution(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref);
  virtual ~ForceContribution();

  void declareForceDatasets(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const;

  void appendForceObservables(MCTraits::PropertyRecord& plist);
  void appendStressObservables(MCTraits::PropertyRecord& plist);
  void fillForceObservables(MCTraits::PropertyRecord& plist);
  void fillStressObservables(MCTraits::PropertyRecord& plist);
  void fillParticleForceList(MCTraits::PropertyRecord& plist, int offset);
  void fillParticleStressList(MCTraits::PropertyRecord& plist, int offset);

  bool getIncludeRepulsion() const noexcept { return include_repulsion_; }
  void setIncludeRepulsion(bool val) noexcept { include_repulsion_ = val; }

  const ParticleSystem::ParticleCoordList& getIonForces() const noexcept { return ion_forces_; }
  void assignForces(const ParticleSystem::ParticleCoordList& force_option);
  void assignForces(WorkFloat val);

  const ParticleSystem::ParticleCoordList& getNuclearRepulsionForces() const noexcept { return nuclear_repulsion_forces_; }
  void assignNuclearRepulsionForces(const ParticleSystem::ParticleCoordList& nuclear_repulsion_forces);

  const SymmetricTensor<WorkFloat, CORE_DIM>& getNuclearRepulsionStress() const noexcept { return nuclear_repulsion_stress_; }
  const SymmetricTensor<WorkFloat, CORE_DIM>& getElecElecStress() const noexcept { return elec_elec_stress_; }
  const SymmetricTensor<WorkFloat, CORE_DIM>& getElecIonStress() const noexcept { return elec_ion_stress_; }
  const SymmetricTensor<WorkFloat, CORE_DIM>& getKineticStress() const noexcept { return kinetic_stress_; }
  const SymmetricTensor<WorkFloat, CORE_DIM>& getTotalStress() const noexcept { return total_stress_; }

protected:
  int force_slot_start_;
  int num_ions_;
  int electron_total_;
  int call_count_;
  bool is_first_eval_;
  bool include_repulsion_;

  ParticleSystem& ion_set_;
  ParticleSystem::ParticleCoordList ion_forces_;
  ParticleSystem::ParticleCoordList nuclear_repulsion_forces_;

  SymmetricTensor<WorkFloat, CORE_DIM> nuclear_repulsion_stress_;
  SymmetricTensor<WorkFloat, CORE_DIM> elec_elec_stress_;
  SymmetricTensor<WorkFloat, CORE_DIM> elec_ion_stress_;
  SymmetricTensor<WorkFloat, CORE_DIM> kinetic_stress_;
  SymmetricTensor<WorkFloat, CORE_DIM> total_stress_;

  std::string output_prefix_;
  std::string pair_label_;

  WorkFloat cut_radius_;
  int m_;
  std::vector<WorkFloat> ck_;
};

}
#endif
