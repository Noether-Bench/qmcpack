

#include "HamiltonianRouter.h"
#include <cassert>
#include "MCHamiltonian.h"

namespace simlib
{
HamiltonianRouter::HamiltonianRouter(bool batched_flag) : batched_flag_(batched_flag) {}


std::vector<MCHamiltonian::FullReal> HamiltonianRouter::auto_evaluate(
    const RefListWithHead<MCHamiltonian>& ham_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets) const
{
  assert(ham_batch.size() == particle_sets.size());
  if (batched_flag_)
    return MCHamiltonian::batch_evaluate(ham_batch, wavefunction_batch, particle_sets);
  else
  {
    std::vector<FullReal> walker_energy_values(ham_batch.size());
    for (size_t iw = 0; iw < ham_batch.size(); iw++)
      walker_energy_values[iw] = ham_batch[iw].tally_walker_energies(wavefunction_batch[iw], particle_sets[iw]);
    return walker_energy_values;
  }
}

std::vector<MCHamiltonian::FullReal> HamiltonianRouter::auto_evaluateWithNonLocalMove(
    const RefListWithHead<MCHamiltonian>& ham_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets) const
{
  assert(ham_batch.size() == particle_sets.size());
  if (batched_flag_)
    return MCHamiltonian::batch_evaluateWithTmoves(ham_batch, wavefunction_batch, particle_sets);
  else
  {
    std::vector<FullReal> walker_energy_values(ham_batch.size());
    for (size_t iw = 0; iw < ham_batch.size(); iw++)
      walker_energy_values[iw] = ham_batch[iw].evaluateWithTmoves(wavefunction_batch[iw], particle_sets[iw]);
    return walker_energy_values;
  }
}

void HamiltonianRouter::auto_computeL2DK(const RefListWithHead<MCHamiltonian>& ham_batch,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   int iel,
                                   std::vector<SpatialTensor>& walker_tensors,
                                   std::vector<PointVec>& drift_shift) const
{
  assert(ham_batch.size() == particle_sets.size());
  assert(ham_batch.size() == walker_tensors.size());
  assert(ham_batch.size() == drift_shift.size());
  if (batched_flag_)
    MCHamiltonian::batch_evalDiffusionAndDrift(ham_batch, particle_sets, iel, walker_tensors, drift_shift);
  else
    for (size_t iw = 0; iw < ham_batch.size(); ++iw)
      ham_batch[iw].evalDiffusionAndDrift(particle_sets[iw], iel, walker_tensors[iw], drift_shift[iw]);
}

void HamiltonianRouter::auto_computeL2D(const RefListWithHead<MCHamiltonian>& ham_batch,
                                  const RefListWithHead<ParticleSystem>& particle_sets,
                                  int iel,
                                  std::vector<SpatialTensor>& walker_tensors) const
{
  assert(ham_batch.size() == particle_sets.size());
  assert(ham_batch.size() == walker_tensors.size());
  if (batched_flag_)
    MCHamiltonian::batch_evalDiffusionTensor(ham_batch, particle_sets, iel, walker_tensors);
  else
    for (size_t iw = 0; iw < ham_batch.size(); ++iw)
      ham_batch[iw].evalDiffusionTensor(particle_sets[iw], iel, walker_tensors[iw]);
}

std::vector<int> HamiltonianRouter::auto_applyNonLocalMoves(const RefListWithHead<MCHamiltonian>& ham_batch,
                                                     const RefListWithHead<TrialWF>& wavefunction_batch,
                                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                                     TmoveOperator& nonlocal_mover) const
{
  assert(ham_batch.size() == particle_sets.size());
  if (batched_flag_)
    return MCHamiltonian::batch_applyNonLocalMoves(ham_batch, wavefunction_batch, particle_sets, nonlocal_mover);
  else
  {
    std::vector<int> accept_counts(ham_batch.size());
    for (size_t iw = 0; iw < ham_batch.size(); iw++)
      accept_counts[iw] = ham_batch[iw].applyNonLocalMoves(wavefunction_batch[iw], particle_sets[iw], nonlocal_mover);
    return accept_counts;
  }
}

}
