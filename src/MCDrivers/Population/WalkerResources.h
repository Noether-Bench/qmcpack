


#ifndef SIMLIB_WALKERRESOURCES_H
#define SIMLIB_WALKERRESOURCES_H

#include <WorkspacePool.h>

namespace simlib
{
struct WalkerResourceSet
{
  WorkspacePool particle_shared;
  WorkspacePool trial_wf_shared;
  WorkspacePool hamiltonian_shared;

  WalkerResourceSet() : particle_shared("ParticleSystem"), trial_wf_shared("TrialWF"), hamiltonian_shared("Hamiltonian") {}
};
}
#endif
