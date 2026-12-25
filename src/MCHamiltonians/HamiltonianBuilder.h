

#ifndef SIMLIB_HAMILTONIAN_BUILDER_H
#define SIMLIB_HAMILTONIAN_BUILDER_H

#include "MCHamiltonians/MCHamiltonian.h"
namespace simlib
{
class HamiltonianBuilder : public MpiContextHolder
{
public:
  using ParticleSetDict = std::map<std::string, const std::unique_ptr<ParticleSystem>>;

  HamiltonianBuilder(const std::string& hamiltonianTag,
                     ParticleSystem& qp,
                     const ParticleSetDict& particle_set,
                     NullableRef<TrialWF>&& optional_wave_function,
                     MpiContext& c);

  bool put(xmlNodePtr cur);

  std::unique_ptr<MCHamiltonian> takeHamiltonian() { return std::move(target_hamiltonian); }

private:
  bool assemble(xmlNodePtr cur);

  void addPairwiseCoulomb(xmlNodePtr cur);
  void addForceTerm(xmlNodePtr cur);
  void addEffectiveCoreTerm(xmlNodePtr cur);
  void addModelCoulombTerm(xmlNodePtr cur, bool physical_flag = false);

  int LatticeKind;
  std::unique_ptr<MCHamiltonian> target_hamiltonian;
  ParticleSystem& targetParticle;
  const ParticleSetDict& particlePool;
  const NullableRef<TrialWF> optional_trial_wf_;
};
}
#endif
