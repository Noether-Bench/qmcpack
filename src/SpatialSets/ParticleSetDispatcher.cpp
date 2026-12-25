

#include "ParticleSetDispatcher.h"

#include <stdexcept>

namespace simlib
{
ParticleSetDispatcher::ParticleSetDispatcher(bool batched_flag) : batched_flag_(batched_flag) {}

void ParticleSetDispatcher::auto_loadWalker(const RefListWithHead<ParticleSystem>& particle_sets,
                                   const RefList<SampleConfig_t>& walker_list,
                                   const std::vector<bool>& rebuild_state,
                                   bool single_move) const
{
  if (batched_flag_)
    ParticleSystem::batch_restoreWalker(particle_sets, walker_list, rebuild_state, single_move);
  else
    for (size_t iw = 0; iw < particle_sets.size(); iw++)
      if (rebuild_state[iw])
      {
        particle_sets[iw].restoreWalker(walker_list[iw], false);
        particle_sets[iw].update(true);
      }
}

void ParticleSetDispatcher::auto_update(const RefListWithHead<ParticleSystem>& particle_sets, bool skipFourier) const
{
  if (batched_flag_)
    ParticleSystem::batch_refresh(particle_sets, skipFourier);
  else
    for (ParticleSystem& particle_set : particle_sets)
      particle_set.update(skipFourier);
}

template<OffsetKind CT>
void ParticleSetDispatcher::auto_makeMoveAllParticles(const RefListWithHead<ParticleSystem>& particle_sets,
                                             const MoveOffsets<CT>& move_offsets,
                                             std::vector<bool>& move_valid_flags) const
{
  if (!batched_flag_)
    throw std::runtime_error("All-particle ParticleSystem transactions do not support walker serialization with in a cohort.");
  ParticleSystem::batch_proposeFullMove(particle_sets, move_offsets, move_valid_flags);
}

void ParticleSetDispatcher::auto_accept_rejectMoveAllParticles(const RefListWithHead<ParticleSystem>& particle_sets,
                                                      const std::vector<bool>& accept_flags) const
{
  if (!batched_flag_)
    throw std::runtime_error("All-particle ParticleSystem transactions do not support walker serialization with in a cohort.");
  ParticleSystem::batch_commitOrRevertFullMove(particle_sets, accept_flags);
}

template<OffsetKind CT>
void ParticleSetDispatcher::auto_makeMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                 int iat,
                                 const MoveOffsets<CT>& step_offsets,
                                 std::vector<bool>& move_valid_flags) const
{
  if (batched_flag_)
    ParticleSystem::batch_proposeMove(particle_sets, iat, step_offsets, move_valid_flags);
  else
    for (size_t iw = 0; iw < particle_sets.size(); iw++)
      if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
        move_valid_flags[iw] = particle_sets[iw].proposeCheckedSpinMove(iat, step_offsets.position_keys[iw], step_offsets.spin_moves[iw]);
      else
        move_valid_flags[iw] = particle_sets[iw].proposeCheckedMove(iat, step_offsets.position_keys[iw]);
}

template<OffsetKind CT>
void ParticleSetDispatcher::auto_accept_rejectMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                          int iat,
                                          const std::vector<bool>& accepted_flags) const
{
  if (batched_flag_)
    ParticleSystem::batch_commitOrRevertMove<CT>(particle_sets, iat, accepted_flags);
  else
    for (size_t iw = 0; iw < particle_sets.size(); iw++)
      particle_sets[iw].commitOrRevertMove(iat, accepted_flags[iw]);
}

void ParticleSetDispatcher::auto_donePbyP(const RefListWithHead<ParticleSystem>& particle_sets) const
{
  if (batched_flag_)
    ParticleSystem::batch_endSingleMoves(particle_sets);
  else
    for (ParticleSystem& particle_set : particle_sets)
      particle_set.endSingleMoves();
}

void ParticleSetDispatcher::auto_saveWalker(const RefListWithHead<ParticleSystem>& particle_sets,
                                   const RefList<SampleConfig_t>& walker_list) const
{
  if (batched_flag_)
    ParticleSystem::batch_storeWalker(particle_sets, walker_list);
  else
    for (size_t iw = 0; iw < particle_sets.size(); iw++)
      particle_sets[iw].storeWalker(walker_list[iw]);
}

template void ParticleSetDispatcher::auto_makeMoveAllParticles<OffsetKind::POS>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                       const MoveOffsets<OffsetKind::POS>& move_offsets,
                                                                       std::vector<bool>& move_valid_flags) const;
template void ParticleSetDispatcher::auto_makeMoveAllParticles<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<ParticleSystem>& particle_sets,
    const MoveOffsets<OffsetKind::SPIN_AUGMENTED>& move_offsets,
    std::vector<bool>& move_valid_flags) const;
template void ParticleSetDispatcher::auto_makeMove<OffsetKind::POS>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                           int iat,
                                                           const MoveOffsets<OffsetKind::POS>& step_offsets,
                                                           std::vector<bool>& move_valid_flags) const;
template void ParticleSetDispatcher::auto_makeMove<OffsetKind::SPIN_AUGMENTED>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                int iat,
                                                                const MoveOffsets<OffsetKind::SPIN_AUGMENTED>& step_offsets,
                                                                std::vector<bool>& move_valid_flags) const;
template void ParticleSetDispatcher::auto_accept_rejectMove<OffsetKind::POS>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                    int iat,
                                                                    const std::vector<bool>& accepted_flags) const;
template void ParticleSetDispatcher::auto_accept_rejectMove<OffsetKind::SPIN_AUGMENTED>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                         int iat,
                                                                         const std::vector<bool>& accepted_flags) const;
}
