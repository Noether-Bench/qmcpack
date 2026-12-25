

#include "CuspCorrectedOrbitalSet.h"

namespace simlib
{
CuspCorrectedOrbitalSet::CuspCorrectedOrbitalSet(const std::string& buffer_label,
                                                         std::unique_ptr<localized_set_type>&& bs,
                                                         size_t orbitals_in_set,
                                                         bool identity,
                                                         ParticleSystem& ion_pset_ptr,
                                                         ParticleSystem& els)
    : ORBITALSet(buffer_label, orbitals_in_set), linCombSet(buffer_label + "_modified", std::move(bs), orbitals_in_set, identity, false), cusp_value(ion_pset_ptr, els, orbitals_in_set)
{}

std::unique_ptr<ORBITALSet> CuspCorrectedOrbitalSet::makeReplica() const
{ return std::make_unique<CuspCorrectedOrbitalSet>(*this); }

void CuspCorrectedOrbitalSet::evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi)
{
  linCombSet.evaluateValuesOnly(P, iat, psi);
  cusp_value.addPsi(P, iat, psi);
}

void CuspCorrectedOrbitalSet::evaluateVdl(const ParticleSystem& P,
                                              int iat,
                                              OrbitalValues& psi,
                                              OrbitalGradients& grad_psi,
                                              OrbitalValues& laplacian_psi)
{
  linCombSet.evaluateVdl(P, iat, psi, grad_psi, laplacian_psi);
  cusp_value.add_vector_vdl(P, iat, psi, grad_psi, laplacian_psi);
}

void CuspCorrectedOrbitalSet::evaluate_by_particle(const ParticleSystem& P,
                                                       int first,
                                                       int last,
                                                       OrbitalValueTable& log_slater_value,
                                                       OrbitalGradTable& grad_logdet,
                                                       OrbitalValueTable& laplacian_logdet)
{
  linCombSet.evaluate_by_particle(P, first, last, log_slater_value, grad_logdet, laplacian_logdet);
  for (size_t i = 0, iat = first; iat < last; i++, iat++)
    cusp_value.add_vdl(P, iat, i, log_slater_value, grad_logdet, laplacian_logdet);
}

}
