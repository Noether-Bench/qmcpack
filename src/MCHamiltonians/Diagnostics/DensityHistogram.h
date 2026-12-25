

#ifndef SIMLIB_DENSITY_HISTOGRAM_H
#define SIMLIB_DENSITY_HISTOGRAM_H
#include "MCHamiltonians/HamiltonianTerm.h"
#include "CoreContainers/CoreArray.h"
#include "FarField/PeriodicCoulombSingleton.h"
namespace simlib
{
using PeriodicHandlerType  = PeriodicCoulombSingleton::PeriodicHandlerType;
using GridBaseAlias       = PeriodicCoulombSingleton::GridBaseAlias;
using RadialSplineType = PeriodicCoulombSingleton::RadialSplineType;

class DensityHistogram : public TermDependsOnlyOnParticleSet
{
public:
  DensityHistogram(ParticleSystem& electron_particle_ref);

  std::string classIdentifier() const override;

  Result_t tally_walker_energies(ParticleSystem& P) override;

  void declareObservableSlots(PropertyRecord& plist);
  void declareObservableSlots(PropertyRecord& plist, PooledValues& obs_buffer) override;
  void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const override;
  void writeObservableValues(PropertyRecord& plist) override;
  void writeParticleValues(PropertyRecord& plist, int offset) override;
  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final;


private:
  bool pbc_enabled_;
  FixedVector<int, CORE_DIM + 1> grid_shape_;
  FixedVector<WorkFloatType, CORE_DIM> bin_width_;
  FixedVector<WorkFloatType, CORE_DIM> inv_bin_width_;
  FixedVector<WorkFloatType, CORE_DIM> inv_extent_;
  FixedVector<WorkFloatType, CORE_DIM> grid_lower_;
  FixedVector<WorkFloatType, CORE_DIM> grid_upper_;
  std::string prefix;

  void resize();

  int binBufferIndex(int i, int j, int k) const noexcept;
};

}
#endif
