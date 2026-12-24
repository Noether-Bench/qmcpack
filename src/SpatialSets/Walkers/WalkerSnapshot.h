

#ifndef SIMLIB_WALKER_SNAPSHOT_H
#define SIMLIB_WALKER_SNAPSHOT_H

#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/Walkers/Replica.h"

namespace simlib
{
struct WalkerSnapshot
{
  using WP       = WalkerSlots::SlotIndex;
  using SampleConfig_t = ParticleSystem::SampleConfig_t;

  ParticleSystem::ParticleCoordList R;
  ParticleSystem::FullReal BranchWeight;
  ParticleSystem::ParticleRealList spin_moves;
  ParticleSystem::ParticleDerivVec G;
  ParticleSystem::ParticleSecondDeriv L;
  ParticleSystem::WorkFloatType LogWaveFunc, PsiSign, PE, KE;

  inline WalkerSnapshot(const ParticleSystem& particle_set) : R(particle_set.R), spin_moves(particle_set.spin_moves) {}

  inline WalkerSnapshot(const SampleConfig_t& w) : R(w.R), BranchWeight(w.BranchWeight), spin_moves(w.spin_moves), G(w.G), L(w.L)
  {
    LogWaveFunc = w.PropertyStore(WP::LOG_WAVEFUNC);
    PsiSign   = w.PropertyStore(WP::PSI_SIGN);
    PE     = w.PropertyStore(WP::LOCAL_POTENTIAL_PROP);
    KE     = w.PropertyStore(WP::LOCAL_ENERGY_PROP) - PE;
  }

  inline size_t getParticleCount() const { return R.size(); }

  inline WalkerSnapshot(int n)
  {
    R.resize(n);
    spin_moves.resize(n);
    G.resize(n);
    L.resize(n);
  }

  inline void copyToWalker(SampleConfig_t& w) const
  {
    w.R                              = R;
    w.BranchWeight                         = BranchWeight;
    w.spin_moves                          = spin_moves;
    w.G                              = G;
    w.L                              = L;
    w.PropertyStore(WP::LOG_WAVEFUNC)         = LogWaveFunc;
    w.PropertyStore(WP::PSI_SIGN)           = PsiSign;
    w.PropertyStore(WP::LOCAL_POTENTIAL_PROP) = PE;
    w.PropertyStore(WP::LOCAL_ENERGY_PROP)    = PE + KE;
  }
};

}
#endif
