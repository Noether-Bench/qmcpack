#ifndef SIMLIB_CROSS_DIST_IMPL_H
#define SIMLIB_CROSS_DIST_IMPL_H

#include "SpatialSets/PeriodicCell/ParticleBoundary3DSoa.h"
#include "SeparationTable.h"
#include "SpatialSets/OffloadCoordStore.h"
#include "OmpDevice/DeviceIntrinsics.hpp"
#include "MiscTools/SplitEvenly.h"
#include "Threading/OmpSupport.h"

namespace simlib
{
template<typename T, unsigned D, int SC>
struct SoaCrossDistances : public DistanceTableBounds<T, D, SC>, public SeparationTableAB
{
  SoaCrossDistances(const ParticleSystem& emitter, const std::string& target_tag)
      : DistanceTableBounds<T, D, SC>(emitter.cellLattice()),
        SeparationTableAB(emitter, target_tag, DistTableMode::NO_MODES),
        offload_enabled_(emitter.getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD),
        padded_source_width_(paddedElemCount<T>(source_count_)),
        full_eval_timer_(allocGlobalTimer("DTAB::evaluate_" + tally_label_, timer_level_detailed)),
        batch_dists_timer_(allocGlobalTimer("DTAB::mw_evalDists_" + tally_label_, timer_level_detailed)),
        single_move_timer_(allocGlobalTimer("DTAB::move_" + tally_label_, timer_level_detailed)),
        commit_timer_(allocGlobalTimer("DTAB::update_" + tally_label_, timer_level_detailed))
  {
    if (offload_enabled_)
    {
      #pragma omp target enter data map(to : this[:1])
    }
  }

  SoaCrossDistances()                          = delete;
  SoaCrossDistances(const SoaCrossDistances&) = delete;
  ~SoaCrossDistances() override
  {
    if (offload_enabled_)
    {
      #pragma omp target exit data map(delete : this[:1])
    }
  }

  void batch_evalSeparations(const RefListWithHead<const SeparationTableAB>& sep_tables,
                    const RefListWithHead<const PositionStore>& pos_store_list,
                    DeviceVector& batch_separations,
                    PinnedByteStaging& offload_staging) const override
  {
    static_assert(D == 3, "SoaCrossDistances::batch_evalSeparations requires 3D coordinates");
    assert(this == &sep_tables.getHead());
    assert(offload_enabled_);
    assert(sep_tables.size() == pos_store_list.size());
    ScopedWallTimer timer_scope_guard(batch_dists_timer_);

    const size_t nw      = sep_tables.size();
    size_t target_total = 0;
    for (const PositionStore& pos_store : pos_store_list)
      target_total += pos_store.size();

    if (target_total == 0 || source_count_ == 0)
      return;

    const size_t padded_width    = padded_source_width_;
    const size_t buf_size_needed = target_total * padded_width;
    if (batch_separations.size() < buf_size_needed)
      batch_separations.resize(buf_size_needed);

    const size_t real_bytes = sizeof(WorkFloatType);
    const size_t int_bytes      = sizeof(int);
    const size_t pointer_bytes      = sizeof(WorkFloatType*);
    const size_t packed_input_size    = nw * pointer_bytes + target_total * D * real_bytes + target_total * int_bytes;
    if (offload_staging.size() < packed_input_size)
      offload_staging.resize(packed_input_size);

    auto* source_dev_ptrs      = reinterpret_cast<WorkFloatType**>(offload_staging.data());
    auto* target_coords_buf = reinterpret_cast<WorkFloatType*>(offload_staging.data() + pointer_bytes * nw);
    auto* walker_slot_ptr =
        reinterpret_cast<int*>(offload_staging.data() + pointer_bytes * nw + target_total * D * real_bytes);

    [[maybe_unused]] const size_t flat_target_count =
        packTargets(sep_tables, pos_store_list, source_dev_ptrs, target_coords_buf, walker_slot_ptr);
    assert(flat_target_count == target_total);

    const int ItemsPerTeam  = 512;
    const size_t num_teams      = (source_count_ + ItemsPerTeam - 1) / ItemsPerTeam;
    auto* dist_out_ptr              = batch_separations.data();
    auto* packed_input_ptr             = offload_staging.data();
    const int local_source_total = static_cast<int>(source_count_);

    #pragma omp target teams distribute collapse(2) num_teams(target_total * num_teams) \
        map(always, to : packed_input_ptr[:packed_input_size])
    for (int iat = 0; iat < static_cast<int>(target_total); ++iat)
      for (int offload_team_id = 0; offload_team_id < static_cast<int>(num_teams); ++offload_team_id)
      {
        const auto* target_coord_ptr = reinterpret_cast<const WorkFloatType*>(packed_input_ptr + pointer_bytes * nw);
        const int walker_serial =
            reinterpret_cast<const int*>(packed_input_ptr + pointer_bytes * nw + target_total * D * real_bytes)[iat];
        const auto* source_x = reinterpret_cast<const WorkFloatType* const*>(packed_input_ptr)[walker_serial];
        const auto* source_y = source_x + padded_width;
        const auto* source_z = source_y + padded_width;
        auto* dist_row_ptr            = dist_out_ptr + iat * padded_width;

        const int first = ItemsPerTeam * offload_team_id;
        const int last  = device_math::min(first + ItemsPerTeam, local_source_total);

        const T target_x = target_coord_ptr[iat * D];
        const T target_y = target_coord_ptr[iat * D + 1];
        const T target_z = target_coord_ptr[iat * D + 2];

        #pragma omp parallel for
        for (int iel = first; iel < last; ++iel)
        {
          const T dx     = source_x[iel] - target_x;
          const T dy     = source_y[iel] - target_y;
          const T dz     = source_z[iel] - target_z;
          dist_row_ptr[iel] = DistanceTableBounds<T, D, SC>::minimumImageDistance(dx, dy, dz);
        }
      }
  }

  inline void move(const ParticleSystem& P, const PointVec& candidate_pos, const IndexInteger iat, bool save_old_values) override
  {
    ScopedWallTimer timer_scope_guard(single_move_timer_);

    DistanceTableBounds<T, D, SC>::batchMinimumImage(candidate_pos, base_point_.getPosStore().getAllPositions(), temp_separation_.data(), temp_shift_,
                                           0, source_count_);
    if (!(table_flags_ & DistTableMode::FULL_TABLE_ALWAYS) && save_old_values)
      DistanceTableBounds<T, D, SC>::batchMinimumImage(P.R[iat], base_point_.getPosStore().getAllPositions(),
                                             separations_[iat].data(), shifts_[iat], 0, source_count_);
  }

  inline void update(IndexInteger iat) override
  {
    ScopedWallTimer timer_scope_guard(commit_timer_);
    std::copy_n(temp_separation_.data(), source_count_, separations_[iat].data());
    for (int cart_axis = 0; cart_axis < D; ++cart_axis)
      std::copy_n(temp_shift_.data(cart_axis), source_count_, shifts_[iat].data(cart_axis));
  }

  inline void tally_walker_energies(const PositionStore& pos_store) override
  {
    ScopedWallTimer timer_scope_guard(full_eval_timer_);
    if (target_count_ != pos_store.size())
      resize(pos_store.size());
#pragma omp parallel
    {
      int first, last;
      SplitEvenlyAligned<int>(source_count_, elemsPerAlignUnit<T>(), omp_get_num_threads(), omp_get_thread_num(), first, last);

      for (int iat = 0; iat < target_count_; ++iat)
        DistanceTableBounds<T, D, SC>::batchMinimumImage(pos_store.getOnePosition(iat),
                                               base_point_.getPosStore().getAllPositions(), separations_[iat].data(),
                                               shifts_[iat], first, last);
    }
  }

private:
  size_t packTargets(const RefListWithHead<const SeparationTableAB>& sep_tables,
                     const RefListWithHead<const PositionStore>& pos_store_list,
                     WorkFloatType** source_dev_ptrs,
                     WorkFloatType* target_coords_buf,
                     int* walker_slot_ptr) const
  {
    size_t flat_target_count = 0;
    for (size_t iw = 0; iw < sep_tables.size(); ++iw)
    {
      const auto& dt     = sep_tables.getDowncastElement<const SoaCrossDistances>(iw);
      const auto& pos_store = pos_store_list[iw];
      assert(source_count_ == dt.source_count_);
      assert(dt.offload_enabled_);

      const auto& offload_coord_store = static_cast<const OffloadCoordStore&>(dt.base_point_.getPosStore());
      assert(offload_coord_store.getAllPositions().capacity() == padded_source_width_);
      source_dev_ptrs[iw] = const_cast<WorkFloatType*>(offload_coord_store.getCoordDevicePtr());

      const auto& position_keys = pos_store.getAllPositions();
      const size_t walker_targets = pos_store.size();
      std::fill_n(walker_slot_ptr + flat_target_count, walker_targets, static_cast<int>(iw));
      for (size_t cart_axis = 0; cart_axis < D; ++cart_axis)
        for (size_t iat = 0; iat < walker_targets; ++iat)
          target_coords_buf[(flat_target_count + iat) * D + cart_axis] = position_keys[iat][cart_axis];
      flat_target_count += walker_targets;
    }
    return flat_target_count;
  }

  void resize(const size_t target_count) override
  {
    target_count_ = target_count;

    if (source_count_ * target_count_ == 0)
      return;

    const int padded_source_width = paddedElemCount<T>(source_count_);
    separations_.resize(target_count_);
    shifts_.resize(target_count_);
    for (int i = 0; i < target_count_; ++i)
    {
      separations_[i].resize(padded_source_width);
      shifts_[i].resize(padded_source_width);
    }

    temp_separation_.resize(padded_source_width);
    temp_shift_.resize(source_count_);
  }

  const bool offload_enabled_;
  const size_t padded_source_width_;
  WallTimer& full_eval_timer_;
  WallTimer& batch_dists_timer_;
  WallTimer& single_move_timer_;
  WallTimer& commit_timer_;
};
}
#endif
