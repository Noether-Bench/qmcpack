

#include "KineticTailCorrection.h"
#include "MCDrivers/Population/WalkerSlots.h"

namespace simlib
{
KineticTailCorrection::KineticTailCorrection(ParticleSystem& one_particle, const TrialWF& psi) : wavefunc_ref_(psi), particle_ref_(one_particle) {}

std::string KineticTailCorrection::classIdentifier() const { return "KineticTailCorrection"; }

bool KineticTailCorrection::put(xmlNodePtr cur) { return true; }

bool KineticTailCorrection::get(std::ostream& os) const
{
  os << "Chiesa index_shift: " << particle_ref_.displayName();
  return true;
}

std::unique_ptr<HamiltonianTerm> KineticTailCorrection::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{
  return std::make_unique<KineticTailCorrection>(qp, psi);
}

KineticTailCorrection::Result_t KineticTailCorrection::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  return stored_value_ = wavefunc_ref_.KineticEnergyCorrection();
}

}
