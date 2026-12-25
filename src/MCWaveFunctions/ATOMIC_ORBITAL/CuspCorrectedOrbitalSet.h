

#ifndef SIMLIB_CUSP_CORRECTED_COEF_SET_H
#define SIMLIB_CUSP_CORRECTED_COEF_SET_H

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MCWaveFunctions/AoBasisBase.h"
#include "LinearComboOrbitalSet.h"
#include "SoaCuspPatch.h"


namespace simlib
{
class CuspCorrectedOrbitalSet : public ORBITALSet
{
public:
  using localized_set_type = LinearComboOrbitalSet::localized_set_type;
  CuspCorrectedOrbitalSet(const std::string& buffer_label,
                              std::unique_ptr<localized_set_type>&& bs,
                              size_t orbitals_in_set,
                              bool identity,
                              ParticleSystem& ion_pset_ptr,
                              ParticleSystem& els);

  CuspCorrectedOrbitalSet(const CuspCorrectedOrbitalSet& in) = default;

  std::string classIdentifier() const final { return "CuspCorrectedOrbitalSet"; }

  std::unique_ptr<ORBITALSet> makeReplica() const final;


  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi) final;

  void evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) final;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) final;
  void finishConstruction() override { linCombSet.finishConstruction(); }

  friend class LinearComboOrbitalBuilder;

private:
  LinearComboOrbitalSet linCombSet;

  SoaCuspPatch cusp_value;
};
}
#endif
