#ifndef SIMLIB_SELF_DIST_IMPL_H
#define SIMLIB_SELF_DIST_IMPL_H

#include "SpatialSets/PeriodicCell/ParticleBoundary3DSoa.h"
#include "SeparationTable.h"
#include "SpatialSets/OffloadCoordStore.h"
#include "OmpDevice/DeviceIntrinsics.hpp"

namespace simlib
{
template<typename T, unsigned D, int SC>
struct SoaSelfDistances : public DistanceTableBounds<T, D, SC>, public SeparationTableAA
{
  SoaSelfDistances(const ParticleSystem& target)
      : DistanceTableBounds<T, D, SC>(target.cellLattice()),
        SeparationTableAA(target, DistTableMode::NO_MODES),
        offload_enabled_(target.getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD),
        padded_target_width_(paddedElemCount<T>(source_count_)),
        batch_range_dist_timer_(allocGlobalTimer("DTAA::mw_evalDistsInRange_" + tally_label_, timer_level_detailed)),
        batch_new_old_dist_timer_(allocGlobalTimer("DTAA::mw_evalNewOldDists_" + tally_label_, timer_level_detailed)),
        single_move_timer_(allocGlobalTimer("DTAA::move_" + tally_label_, timer_level_detailed))
  {
    if (offload_enabled_)
    {
      #pragma omp target enter data map(to : this[:1])
    }
  }

  SoaSelfDistances()                          = delete;
  SoaSelfDistances(const SoaSelfDistances&) = delete;
  ~SoaSelfDistances() override
  {
    if (offload_enabled_)
    {
      #pragma omp target exit data map(delete : this[:1])
    }
  }

  inline void tally_walker_energies(const PositionStore& pos_store) override { assert(pos_store.size() == target_count_); }

  using SeparationTableAA::fillSepRow;
  inline void move(const ParticleSystem& P, const PointVec& candidate_pos, const IndexInteger iat, bool save_old_values) override
  {
    const size_t n = P.particleCount();
    assert(n > 0);
    ScopedWallTimer timer_scope_guard(single_move_timer_);

    if (temp_separation_.size() != n)
    {
      temp_separation_.resize(n);
      temp_shift_.resize(n);
    }
    DistanceTableBounds<T, D, SC>::batchMinimumImage(candidate_pos, P.getPosStore().getAllPositions(), temp_separation_.data(), temp_shift_, 0, n,
                                           iat);
    if (save_old_values)
    {
      if (old_separation_.size() != n)
      {
        old_separation_.resize(n);
        old_shift_.resize(n);
      }
      DistanceTableBounds<T, D, SC>::batchMinimumImage(P.R[iat], P.getPosStore().getAllPositions(), old_separation_.data(), old_shift_,
                                             0, n, iat);
      old_separation_[iat] = std::numeric_limits<T>::max();
    }
  }

  void batch_move(const RefListWithHead<SeparationTable>& sep_tables,
               const RefListWithHead<ParticleSystem>& particle_sets,
               const std::vector<PointVec>& trial_pos_list,
               const IndexInteger iat,
               bool save_old_values = true) const override
  {
    if (!(table_flags_ & DistTableMode::HOST_TEMP_DATA))
      return;

    for (int iw = 0; iw < sep_tables.size(); iw++)
      sep_tables[iw].move(particle_sets[iw], trial_pos_list[iw], iat, save_old_values);
  }

  inline void update(IndexInteger iat) override {}

  void batch_evalSeparationsInRange(const RefListWithHead<SeparationTable>& sep_tables,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           size_t subset_begin,
                           size_t subset_end,
                           DeviceVector& batch_separations) const override
  {
    assert(offload_enabled_);
    auto& dt_head          = sep_tables.getDowncastHead<SoaSelfDistances>();
    const size_t range_count = subset_end - subset_begin;

    ScopedWallTimer timer_scope_guard(dt_head.batch_range_dist_timer_);

    auto& pset_head = particle_sets.getHead();

    const size_t nw              = sep_tables.size();
    const auto local_source_total = pset_head.particleCount();
    const auto padded_width        = dt_head.padded_target_width_;
    const size_t buf_size_needed   = nw * range_count * padded_width;
    if (batch_separations.size() < buf_size_needed)
      batch_separations.resize(buf_size_needed);
    auto* range_dist_ptr = batch_separations.data();

    const int ItemsPerTeam = 512;
    const size_t num_teams     = (local_source_total + ItemsPerTeam - 1) / ItemsPerTeam;

    auto& coordinates_head = static_cast<const OffloadCoordStore&>(pset_head.getPosStore());

    auto* coord_dev_list_ptr = coordinates_head.getBatchCoordDevPtrs().data();
    #pragma omp target teams distribute collapse(2) num_teams(nw * num_teams)
    for (int iw = 0; iw < nw; ++iw)
      for (int offload_team_id = 0; offload_team_id < num_teams; offload_team_id++)
      {
        const auto* source_x = coord_dev_list_ptr[iw];
        const auto* source_y = source_x + padded_width;
        const auto* source_z = source_y + padded_width;
        const size_t first   = ItemsPerTeam * offload_team_id;
        const size_t last    = device_math::min(first + ItemsPerTeam, local_source_total);
        T* walker_rows       = range_dist_ptr + range_count * iw * padded_width;

        #pragma omp parallel for
        for (int iel = first; iel < last; iel++)
        {
          for (int subset_row = 0; subset_row < range_count; subset_row++)
          {
            T* pair_separation          = walker_rows + (range_count - 1 - subset_row) * padded_width;
            size_t partner_index = subset_row + subset_begin;

            const bool lower_pair  = partner_index < iel;
            const size_t to_index   = lower_pair ? partner_index : local_source_total - 1 - partner_index;
            const size_t from_index = lower_pair ? static_cast<size_t>(iel) : local_source_total - 1 - iel;

            const T dx = source_x[to_index] - source_x[from_index];
            const T dy = source_y[to_index] - source_y[from_index];
            const T dz = source_z[to_index] - source_z[from_index];

            pair_separation[iel] = DistanceTableBounds<T, D, SC>::minimumImageDistance(dx, dy, dz);
          }
        }
      }
  }

  void batch_evalNewOldSeparations(const RefListWithHead<ParticleSystem>& particle_sets,
                          IndexInteger iat,
                          DeviceVector& batch_new_old_shifts) const override
  {
    assert(offload_enabled_);
    ScopedWallTimer timer_scope_guard(batch_new_old_dist_timer_);

    auto& pset_head            = particle_sets.getHead();
    const size_t nw              = particle_sets.size();
    const size_t source_total_count = pset_head.particleCount();
    const size_t padded_width      = padded_target_width_;
    const size_t per_walker_pitch     = padded_width * (D + 1);
    const size_t buf_size_needed   = 2 * nw * per_walker_pitch;
    if (batch_new_old_shifts.size() < buf_size_needed)
      batch_new_old_shifts.resize(buf_size_needed);
    auto* dist_disp_ptr = batch_new_old_shifts.data();

    const int ItemsPerTeam = 512;
    const size_t num_teams     = (source_total_count + ItemsPerTeam - 1) / ItemsPerTeam;

    auto& coordinates_head    = static_cast<const OffloadCoordStore&>(pset_head.getPosStore());
    auto* coord_dev_list_ptr     = coordinates_head.getBatchCoordDevPtrs().data();
    auto* batch_new_pos_data           = coordinates_head.getBatchNewPosBuffer().data();
    const size_t batch_new_pos_stride = coordinates_head.getBatchNewPosBuffer().capacity();

    #pragma omp target teams distribute collapse(2) num_teams(nw * num_teams)
    for (int iw = 0; iw < nw; ++iw)
      for (int offload_team_id = 0; offload_team_id < num_teams; offload_team_id++)
      {
        auto* source_coord_dev_ptr = coord_dev_list_ptr[iw];
        const size_t first   = ItemsPerTeam * offload_team_id;
        const size_t last    = device_math::min(first + ItemsPerTeam, source_total_count);

        T* const endpoint_dist[2] = {dist_disp_ptr + iw * per_walker_pitch, dist_disp_ptr + (iw + nw) * per_walker_pitch};

        T endpoint_pos[2][D];
        for (int cart_axis = 0; cart_axis < D; cart_axis++)
          endpoint_pos[0][cart_axis] = -batch_new_pos_data[cart_axis * batch_new_pos_stride + iw];
        for (int cart_axis = 0; cart_axis < D; cart_axis++)
          endpoint_pos[1][cart_axis] = source_coord_dev_ptr[cart_axis * padded_width + iat];

        #pragma omp parallel for
        for (int iel = first; iel < last; iel++)
        {
          for (int endpoint = 0; endpoint < 2; endpoint++)
            DistanceTableBounds<T, D, SC>::batchMinimumImageOffload(endpoint_pos[endpoint], source_coord_dev_ptr, padded_width,
                                                          endpoint_dist[endpoint], endpoint_dist[endpoint] + padded_width,
                                                          padded_width, iel, iat);
          for (int cart_axis = 1; cart_axis <= D; cart_axis++)
            endpoint_dist[1][cart_axis * padded_width + iel] = -endpoint_dist[1][cart_axis * padded_width + iel];
        }
        if (iat >= first && iat < last)
          endpoint_dist[1][iat] = std::numeric_limits<T>::max();
      }
  }

  void fillSepRow(const PositionStore& pos_store,
               IndexInteger iat,
               SeparationRow& r,
               ShiftRow& dr,
               IndexInteger first,
               IndexInteger last) const override
  {
    assert(iat >= 0 && static_cast<size_t>(iat) < pos_store.size());
    assert(first >= 0 && first <= last && static_cast<size_t>(last) <= pos_store.size());
    assert(static_cast<size_t>(last) <= r.size() && static_cast<size_t>(last) <= dr.size());
    if (first == last)
      return;
    DistanceTableBounds<T, D, SC>::batchMinimumImage(pos_store.getOnePosition(iat), pos_store.getAllPositions(), r.data(), dr,
                                           first, last, iat);
  }

private:
  const bool offload_enabled_;
  const size_t padded_target_width_;
  WallTimer& batch_range_dist_timer_;
  WallTimer& batch_new_old_dist_timer_;
  WallTimer& single_move_timer_;
};
}
#endif
