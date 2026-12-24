#include "MCHamiltonians/ProximityPartition.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "type_traits/CoerceToReal.h"
namespace simlib
{
ProximityPartition::ProximityPartition(ParticleSystem& electron_particle_ref, const ParticleSystem& ion_pset_ptr)
    : distTableIndex(electron_particle_ref.attachDistTable(ion_pset_ptr)), NumElec(electron_particle_ref.particleCount()), IonPopulation(ion_pset_ptr.particleCount()), decay_pow(4.0)
{
  decay_values.resize(NumElec, IonPopulation);
  decay_grads.resize(NumElec, IonPopulation);
}

ProximityPartition::WorkFloatType ProximityPartition::f(WorkFloatType r) { return std::pow(r, -decay_pow); }

ProximityPartition::WorkFloatType ProximityPartition::df(WorkFloatType r) { return -decay_pow * std::pow(r, -(decay_pow + 1)); }
void ProximityPartition::computeIntermediates(ParticleSystem& P, const ParticleSystem& ion_pset_ptr)
{
  const auto& cross_table(P.getCrossDistTable(distTableIndex));
  for (size_t iel = 0; iel < NumElec; ++iel)
  {
    const auto& pair_separation = cross_table.distanceRowAt(iel);
    const auto& dr   = cross_table.getShiftRow(iel);
    for (size_t ion_loop_index = 0; ion_loop_index < IonPopulation; ++ion_loop_index)
    {
      decay_values[iel][ion_loop_index] = f(pair_separation[ion_loop_index]);
      decay_grads[iel][ion_loop_index] = -dr[ion_loop_index] *
          (df(pair_separation[ion_loop_index]) / pair_separation[ion_loop_index]);
    }
  }
}

void ProximityPartition::getWeights(int iat, ParticleRealList& w, ForceVec_t& weight_grad)
{
  for (size_t iel = 0; iel < NumElec; iel++)
  {
    WorkFloatType decay_norm = 0.0;
    PointVec norm_gradient  = 0.0;
    for (size_t ion_loop_index = 0; ion_loop_index < IonPopulation; ion_loop_index++)
    {
      decay_norm += decay_values[iel][ion_loop_index];
      norm_gradient += decay_grads[iel][ion_loop_index];
    }
    w[iel]      = decay_values[iel][iat] / decay_norm;
    weight_grad[iel] = decay_grads[iel][iat] / decay_norm - w[iel] * norm_gradient / decay_norm;
  }
}
void ProximityPartition::computeWeightedForce(ParticleSystem& P,
                                         const ParticleSystem& ion_pset_ptr,
                                         ForceVec_t& dEl,
                                         ParticleDerivVec& logpsi_param_derivs,
                                         ForceVec_t& elec_force_out,
                                         ForceVec_t& wfn_force_out)
{
  elec_force_out  = 0;
  wfn_force_out = 0;
  ParticleRealList w;
  ForceVec_t swt_weight_gradient;
  w.resize(NumElec);
  swt_weight_gradient.resize(NumElec);

  PointVec wfn_grad = 0;
  computeIntermediates(P, ion_pset_ptr);

  for (size_t iat = 0; iat < IonPopulation; iat++)
  {
    w     = 0;
    swt_weight_gradient = 0;
    getWeights(iat, w, swt_weight_gradient);
    for (size_t iel = 0; iel < NumElec; iel++)
    {
      elec_force_out[iat] += w[iel] * dEl[iel];

#if defined(MC_COMPLEX)
      coerceToReal(logpsi_param_derivs[iel], wfn_grad);
#else
      wfn_grad = logpsi_param_derivs[iel];
#endif
      wfn_force_out[iat] += w[iel] * wfn_grad + 0.5 * swt_weight_gradient[iel];
    }
  }

}

}
