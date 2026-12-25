

#ifndef SIMLIB_PERIODIC_BREAKUP_FORCE_HAMILTONIAN_H
#define SIMLIB_PERIODIC_BREAKUP_FORCE_HAMILTONIAN_H
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"

namespace simlib
{
struct PeriodicBreakupForce : public TermDependsOnlyOnParticleSet, public ForceContribution
{
  using PeriodicHandlerType  = PeriodicCoulombSingleton::PeriodicHandlerType;
  using GridBaseAlias       = PeriodicCoulombSingleton::GridBaseAlias;
  using RadialSplineType = PeriodicCoulombSingleton::RadialSplineType;

  WorkFloatType CutRadius;
  int weight_pow;
  int num_basis;
  Table2D<WorkFloatType> BasisInv;
  Vector<WorkFloatType> h;
  Vector<WorkFloatType> c;

  ParticleSystem& IonParticleSet;
  std::shared_ptr<const PeriodicHandlerType> dAB;
  int SpeciesATotal;
  int SpeciesBTotal;
  int SetACount;
  int NumElecs;

  std::vector<WorkFloatType> Zat;
  std::vector<WorkFloatType> Qat;
  std::vector<WorkFloatType> spec_charge;
  std::vector<WorkFloatType> ElecCharges;

  bool needs_initial_setup;

  PeriodicBreakupForce(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref, bool initial_call = true);

  std::string classIdentifier() const override { return "PeriodicBreakupForce"; }

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void BuildBasisMatrix();
  void initSplit(ParticleSystem& P);

  void evaluateLongRange(ParticleSystem&);
  void evaluateShortRange(ParticleSystem&);
  void evaluateShortRange_AA();
  void evaluateLongRange_AA();

  Result_t cutoff_filter(WorkFloatType r);

  void declareObservables(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const override
  {
    declareForceDatasets(observable_handles, file);
  }

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override;


  void writeObservableValues(PropertyRecord& plist) override
  {
    HamiltonianTerm::writeObservableValues(plist);
    fillForceObservables(plist);
  }

  void writeParticleValues(PropertyRecord& plist, int offset) override
  {
    HamiltonianTerm::writeParticleValues(plist, offset);
    fillParticleForceList(plist, offset);
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final;

  bool put(xmlNodePtr cur) override;

  bool get(std::ostream& os) const override
  {
    os << "Ceperley Force Estimator Hamiltonian: " << pair_label_;
    return true;
  }

  int getNuclearTableID() const { return dist_intra_ID; }

private:
  const int dist_intra_ID;
  const int elec_ion_ID;
};

}
#endif
