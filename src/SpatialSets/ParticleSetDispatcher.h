

#ifndef SIMLIB_PARTICLE_DISPATCH_H
#define SIMLIB_PARTICLE_DISPATCH_H

#include "ParticleSystem.h"

namespace simlib
{
class ParticleSetDispatcher
{
public:
  using SampleConfig_t          = ParticleSystem::SampleConfig_t;
  using ParticlePoint = ParticleSystem::ParticlePoint;
  using ScalarReal          = ParticleSystem::ScalarReal;

  ParticleSetDispatcher(bool batched_flag);

  void auto_loadWalker(const RefListWithHead<ParticleSystem>& particle_sets,
                       const RefList<SampleConfig_t>& walker_list,
                       const std::vector<bool>& rebuild_state,
                       bool single_move) const;

  void auto_update(const RefListWithHead<ParticleSystem>& particle_sets, bool skipFourier = false) const;

  template<OffsetKind CT>
  void auto_makeMoveAllParticles(const RefListWithHead<ParticleSystem>& particle_sets,
                                 const MoveOffsets<CT>& move_offsets,
                                 std::vector<bool>& move_valid_flags) const;

  void auto_accept_rejectMoveAllParticles(const RefListWithHead<ParticleSystem>& particle_sets,
                                          const std::vector<bool>& accept_flags) const;

  template<OffsetKind CT>
  void auto_makeMove(const RefListWithHead<ParticleSystem>& particle_sets,
                     int iat,
                     const MoveOffsets<CT>& step_offsets,
                     std::vector<bool>& move_valid_flags) const;

  template<OffsetKind CT>
  void auto_accept_rejectMove(const RefListWithHead<ParticleSystem>& particle_sets,
                              int iat,
                              const std::vector<bool>& accepted_flags) const;

  void auto_saveWalker(const RefListWithHead<ParticleSystem>& particle_sets, const RefList<SampleConfig_t>& walker_list) const;

  void auto_donePbyP(const RefListWithHead<ParticleSystem>& particle_sets) const;

private:
  bool batched_flag_;
};
}

#endif
