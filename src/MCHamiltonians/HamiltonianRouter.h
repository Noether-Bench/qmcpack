

#ifndef SIMLIB_HAMILTONIAN_ROUTER_H
#define SIMLIB_HAMILTONIAN_ROUTER_H

#include "MCHamiltonian.h"

namespace simlib
{
class HamiltonianRouter
{
public:
  using FullReal = MCHamiltonian::FullReal;
  using PointVec          = MCHamiltonian::PointVec;
  using SpatialTensor       = MCHamiltonian::SpatialTensor;

  HamiltonianRouter(bool batched_flag);

  std::vector<FullReal> auto_evaluate(const RefListWithHead<MCHamiltonian>& ham_batch,
                                              const RefListWithHead<TrialWF>& wavefunction_batch,
                                              const RefListWithHead<ParticleSystem>& particle_sets) const;

  std::vector<FullReal> auto_evaluateWithNonLocalMove(const RefListWithHead<MCHamiltonian>& ham_batch,
                                                           const RefListWithHead<TrialWF>& wavefunction_batch,
                                                           const RefListWithHead<ParticleSystem>& particle_sets) const;

  void auto_computeL2DK(const RefListWithHead<MCHamiltonian>& ham_batch,
                        const RefListWithHead<ParticleSystem>& particle_sets,
                        int iel,
                        std::vector<SpatialTensor>& walker_tensors,
                        std::vector<PointVec>& drift_shift) const;

  void auto_computeL2D(const RefListWithHead<MCHamiltonian>& ham_batch,
                       const RefListWithHead<ParticleSystem>& particle_sets,
                       int iel,
                       std::vector<SpatialTensor>& walker_tensors) const;

  std::vector<int> auto_applyNonLocalMoves(const RefListWithHead<MCHamiltonian>& ham_batch,
                                          const RefListWithHead<TrialWF>& wavefunction_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          TmoveOperator& nonlocal_mover) const;

private:
  bool batched_flag_;
};
}

#endif
