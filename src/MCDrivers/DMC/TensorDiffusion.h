
#ifndef SIMLIB_TENSORDIFFUSION_H
#define SIMLIB_TENSORDIFFUSION_H

#include "ConfigDefs.h"
#include "SpatialSets/MoveOffsets.hpp"
#include "SpatialSets/ParticleSetDispatcher.h"
#include "MCHamiltonians/HamiltonianRouter.h"
#include "MCDrivers/TimeStepScales.hpp"
#include "MCWaveFunctions/TrialWFGradients.hpp"

namespace simlib
{
class TensorDiffusion : public MCTraits
{
public:
  using SpatialTensor = MCHamiltonian::SpatialTensor;

  struct MoveScratch
  {
    explicit MoveScratch(size_t walker_population = 0) { resize(walker_population); }

    void resize(size_t walker_population);

    std::vector<bool> walker_reject_flags;
    std::vector<bool> proposal_ok;
    std::vector<SpatialTensor> walker_tensors;
    std::vector<PointVec> drift_shift;
  };

  /// dispatchers and per-walker objects of the cohort a proposal is staged for
  struct CohortRefs
  {
    const ParticleSetDispatcher& particle_batcher;
    const HamiltonianRouter& hamiltonian_batcher;
    const RefListWithHead<ParticleSystem>& walker_electron_sets;
    const RefListWithHead<MCHamiltonian>& hamiltonian_per_walker;
  };

  static void stageProposal(const TimeStepScales<WorkFloatType, OffsetKind::POS>& tau_params,
                          const TrialWFGradients<OffsetKind::POS>& grads_current,
                          int iat,
                          const CohortRefs& cohort_refs,
                          MoveOffsets<OffsetKind::POS>& noise_draws,
                          MoveOffsets<OffsetKind::POS>& proposed_steps,
                          std::vector<WorkFloatType>& log_green_fwd,
                          std::vector<bool>& move_valid_flags,
                          MoveScratch& workspace);

  static void maskInvalidMoves(std::vector<bool>& move_valid_flags, const MoveScratch& workspace);

  static PointVec computeCorrectedDrift(WorkFloatType timestep_over_mass,
                                    const SpatialDeriv& log_psi_gradient,
                                    const SpatialTensor& diffusion_matrix,
                                    PointVec drift_offset);

  static void applyDiffusionStep(const SpatialTensor& diffusion_matrix,
                           PointVec& noise_draw,
                           PointVec& proposed_step);
};
}

#endif
