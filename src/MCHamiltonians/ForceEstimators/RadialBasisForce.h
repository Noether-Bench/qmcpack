

#ifndef SIMLIB_RADIAL_BASIS_FORCE_HAMILTONIAN_H
#define SIMLIB_RADIAL_BASIS_FORCE_HAMILTONIAN_H
#include "MCHamiltonians/ForceEstimators/ForceContribution.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "FarField/PeriodicCoulombSingleton.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"

namespace simlib
{
struct RadialBasisForce : public TermDependsOnlyOnParticleSet, public ForceContribution
{
private:
  const int dist_intra_ID;
  const int elec_ion_ID;

public:
  double CutRadius;
  int weight_pow;
  int num_basis;
  Table2D<FullReal> BasisInv;
  Vector<FullReal> h;
  Vector<FullReal> c;

  RadialBasisForce(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref);

  std::string classIdentifier() const override { return "RadialBasisForce"; }

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void BuildBasisMatrix();

  void declareObservables(std::vector<ObservableWriter>& observable_handles, h5io_store& file) const override
  {
    declareForceDatasets(observable_handles, file);
  }

  void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer) override { appendForceObservables(plist); }

  void writeObservableValues(PropertyRecord& plist) override { fillForceObservables(plist); }

  void evaluate_NuclearRepulsion(ParticleSystem::ParticleCoordList& force_option) const;

  void writeParticleValues(PropertyRecord& plist, int offset) override { fillParticleForceList(plist, offset); }
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final;

  bool put(xmlNodePtr cur) override;

  bool get(std::ostream& os) const override
  {
    os << "Ceperley Force Estimator Hamiltonian: " << pair_label_;
    return true;
  }
};

}
#endif
