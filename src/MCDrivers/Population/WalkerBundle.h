
#ifndef SIMLIB_WALKERBUNDLE_H
#define SIMLIB_WALKERBUNDLE_H

#include "ConfigDefs.h"
#include "SpatialSets/Walkers/Replica.h"

namespace simlib
{

class TrialWF;

struct WalkerBundle
{
  WalkerBundle(Replica<MCTraits, ParticleOnLatticeTraits>& walker_handle, ParticleSystem& particle_set_in, TrialWF& trial_wf_in) : walker(walker_handle), particle_set(particle_set_in), twf(trial_wf_in) {}
;
  Replica<MCTraits, ParticleOnLatticeTraits>& walker;
  ParticleSystem& particle_set;
  TrialWF& twf;
};

}

#endif
