

#ifndef SIMLIB_KINETIC_CORRECTION_H
#define SIMLIB_KINETIC_CORRECTION_H
#include "MCHamiltonians/HamiltonianTerm.h"
#include "MCWaveFunctions/TrialWF.h"

namespace simlib
{
class KineticTailCorrection : public HamiltonianTerm
{
public:
  KineticTailCorrection(ParticleSystem& one_particle, const TrialWF& psi);

  std::string classIdentifier() const override;

  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) override;

  bool put(xmlNodePtr cur) override;

  bool get(std::ostream& os) const override;

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const final;

private:
  const TrialWF& wavefunc_ref_;
  ParticleSystem& particle_ref_;
};

}

#endif
