

#ifndef SIMLIB_PROXIMITY_PARTITION_H
#define SIMLIB_PROXIMITY_PARTITION_H

#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"

namespace simlib
{
class ProximityPartition : public MCTraits
{
  using ParticleRealList   = ParticleSystem::ParticleRealList;
  using ForceVec_t          = ParticleSystem::ParticleCoordList;
  using ParticleDerivVec = ParticleSystem::ParticleDerivVec;

public:
  ProximityPartition(ParticleSystem& electron_particle_ref, const ParticleSystem& ion_pset_ptr);

  WorkFloatType f(WorkFloatType r);

  WorkFloatType df(WorkFloatType r);

  inline void setWarpExponent(WorkFloatType decay_pow_in) { decay_pow = decay_pow_in; };

  void getWeights(int iat, ParticleRealList& w, ForceVec_t& weight_grad);

  void computeWeightedForce(ParticleSystem& electron_particles,
                  const ParticleSystem& ion_pset_ptr,
                  ForceVec_t& dEl,
                  ParticleDerivVec& logpsi_param_derivs,
                  ForceVec_t& elec_force_out,
                  ForceVec_t& wfn_force_out);

private:
  void computeIntermediates(ParticleSystem& P, const ParticleSystem& ion_pset_ptr);


  const int distTableIndex;
  const int NumElec;
  const int IonPopulation;

  WorkFloatType decay_pow;
  Table2D<WorkFloatType> decay_values;
  Table2D<PointVec> decay_grads;
};
}
#endif
