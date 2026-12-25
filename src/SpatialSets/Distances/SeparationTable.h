

#ifndef SIMLIB_SEPARATIONTABLEDATAIMPL_H
#define SIMLIB_SEPARATIONTABLEDATAIMPL_H

#include "SpatialSets/ParticleSystem.h"
#include <limits>
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "CPU/VECTORIZED/simd_default_allocator.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "CoreSoA/SoaStorage.h"
#include "DistTableMode.h"

namespace simlib
{
class SeparationTable
{
public:
  static constexpr unsigned DIM = CORE_DIM;

  using IndexInteger           = MCTraits::IndexInteger;
  using WorkFloatType            = MCTraits::WorkFloatType;
  using PointVec             = MCTraits::PointVec;
  using SeparationRow             = Vector<WorkFloatType, simd_default_allocator<WorkFloatType>>;
  using ShiftRow            = SoaStorage<WorkFloatType, DIM>;
  using DeviceVector       = Vector<WorkFloatType, AlignedMappedAllocator<WorkFloatType>>;
  using PinnedByteStaging = Vector<char, PageLockedMappedAllocator<char>>;

protected:
  const ParticleSystem& base_point_;

  const size_t source_count_;
  size_t target_count_ = 0;

  const std::string tally_label_;

  DistTableMode table_flags_;

public:
  SeparationTable(const ParticleSystem& emitter, const std::string& target_tag, DistTableMode modes)
      : base_point_(emitter), source_count_(emitter.particleCount()), tally_label_(emitter.displayName() + "_" + target_tag), table_flags_(modes)
  {}

  SeparationTable(const SeparationTable&) = delete;

  virtual ~SeparationTable() = default;

  inline DistTableMode getTableFlags() const { return table_flags_; }

  const ParticleSystem& get_source_particles() const { return base_point_; }

  void tally_walker_energies(ParticleSystem& P) { tally_walker_energies(P.getPosStore()); }

  inline void setTableFlags(DistTableMode modes) { table_flags_ = modes; }

  void batch_evaluate(const RefListWithHead<SeparationTable>& sep_tables,
                   const RefListWithHead<ParticleSystem>& particle_sets) const
  {
    RefListWithHead<const PositionStore> pos_store_list(particle_sets.getHead().getPosStore());
    for (int iw = 0; iw < sep_tables.size(); iw++)
      pos_store_list.push_back(particle_sets[iw].getPosStore());
    batch_evaluate(sep_tables, pos_store_list);
  }

  inline const std::string& displayName() const { return tally_label_; }

  inline size_t atom_list() const { return base_point_.particleCount(); }

  inline size_t targets() const { return target_count_; }

  inline size_t source_spec() const { return source_count_; }

  virtual void tally_walker_energies(const PositionStore& pos_store) = 0;
  void batch_rebuildState(const RefListWithHead<SeparationTable>& sep_tables,
                          const std::vector<bool>& rebuild_state,
                          const RefListWithHead<ParticleSystem>& particle_sets) const
  {
    forFlaggedWalkers(rebuild_state, sep_tables.size(),
                      [&](int iw) { sep_tables[iw].tally_walker_energies(particle_sets[iw]); });
  }

  void batch_evaluate(const RefListWithHead<SeparationTable>& sep_tables,
                   const RefListWithHead<const PositionStore>& pos_store_list) const
  {
    for (int iw = 0; iw < sep_tables.size(); iw++)
      sep_tables[iw].tally_walker_energies(pos_store_list[iw]);
  }

  virtual void move(const ParticleSystem& P, const PointVec& candidate_pos, const IndexInteger iat, bool save_old_values = true) = 0;

  virtual void batch_move(const RefListWithHead<SeparationTable>& sep_tables,
                       const RefListWithHead<ParticleSystem>& particle_sets,
                       const std::vector<PointVec>& trial_pos_list,
                       const IndexInteger iat,
                       bool save_old_values = true) const
  {
    for (int iw = 0; iw < sep_tables.size(); iw++)
      sep_tables[iw].move(particle_sets[iw], trial_pos_list[iw], iat, save_old_values);
  }

  virtual void update(IndexInteger jat) = 0;

  void batch_refresh(const RefListWithHead<SeparationTable>& sep_tables,
                 IndexInteger jat,
                 const std::vector<bool>& accepted_flags) const
  {
    forFlaggedWalkers(accepted_flags, sep_tables.size(), [&](int iw) { sep_tables[iw].update(jat); });
  }

  virtual int find_closest_source(IndexInteger iat, WorkFloatType& r, PointVec& dr, bool proposal_pos) const = 0;

protected:
  template<typename Visit>
  static void forFlaggedWalkers(const std::vector<bool>& flags, int nw, Visit&& visit)
  {
    for (int iw = 0; iw < nw; iw++)
      if (flags[iw])
        visit(iw);
  }
};

class SeparationTableAA : public SeparationTable
{
protected:
  SeparationRow temp_separation_;

  ShiftRow temp_shift_;

  SeparationRow old_separation_;

  ShiftRow old_shift_;

public:
  SeparationTableAA(const ParticleSystem& target, DistTableMode modes) : SeparationTable(target, target.displayName(), modes)
  {
    target_count_ = source_count_;
  }

  const SeparationRow& getTempSeparations() const { return temp_separation_; }

  const ShiftRow& getTempShifts() const { return temp_shift_; }

  const SeparationRow& getOldSeparations() const { return old_separation_; }

  const ShiftRow& getOldShifts() const { return old_shift_; }

  virtual void batch_evalNewOldSeparations(const RefListWithHead<ParticleSystem>& particle_sets,
                                  IndexInteger iat,
                                  DeviceVector& batch_new_old_shifts) const = 0;

  virtual void batch_evalSeparationsInRange(const RefListWithHead<SeparationTable>& sep_tables,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   size_t subset_begin,
                                   size_t subset_end,
                                   DeviceVector& batch_separations) const = 0;

  virtual void fillSepRow(const PositionStore& pos_store,
                       IndexInteger iat,
                       SeparationRow& r,
                       ShiftRow& dr,
                       IndexInteger first,
                       IndexInteger last) const = 0;

  int find_closest_source(IndexInteger iat, WorkFloatType& r, PointVec& dr, bool proposal_pos) const final
  {
    const size_t n = base_point_.particleCount();
    assert(n > 1);
    WorkFloatType min_separation = std::numeric_limits<WorkFloatType>::max();
    int index         = -1;
    if (proposal_pos)
    {
      assert(temp_separation_.size() == n);
      for (int jat = 0; jat < static_cast<int>(n); ++jat)
        if (temp_separation_[jat] < min_separation && jat != iat)
        {
          min_separation = temp_separation_[jat];
          index    = jat;
        }
      assert(index >= 0);
      dr = temp_shift_[index];
    }
    else
    {
      SeparationRow row_separation(n);
      ShiftRow row_shift(n);
      fillSepRow(base_point_.getPosStore(), iat, row_separation, row_shift, 0, static_cast<IndexInteger>(n));
      for (int jat = 0; jat < static_cast<int>(n); ++jat)
        if (row_separation[jat] < min_separation && jat != iat)
        {
          min_separation = row_separation[jat];
          index    = jat;
        }
      assert(index != iat && index >= 0);
      dr = row_shift[index];
    }
    r = min_separation;
    return index;
  }

  void fillSepRow(const ParticleSystem& P, IndexInteger iat, SeparationRow& r, ShiftRow& dr, IndexInteger first, IndexInteger last) const
  {
    fillSepRow(P.getPosStore(), iat, r, dr, first, last);
  }
};

class SeparationTableAB : public SeparationTable
{
private:
  virtual void resize(const size_t target_count) = 0;

protected:
  std::vector<SeparationRow> separations_;

  std::vector<ShiftRow> shifts_;

  SeparationRow temp_separation_;

  ShiftRow temp_shift_;

public:
  SeparationTableAB(const ParticleSystem& emitter, const std::string& target_tag, DistTableMode modes)
      : SeparationTable(emitter, target_tag, modes)
  {}

  const std::vector<SeparationRow>& getSeparations() const { return separations_; }

  const std::vector<ShiftRow>& getShifts() const { return shifts_; }

  const ShiftRow& getShiftRow(int iel) const { return shifts_[iel]; }

  const SeparationRow& getTempSeparations() const { return temp_separation_; }

  const ShiftRow& getTempShifts() const { return temp_shift_; }

  int find_closest_source(IndexInteger iat, WorkFloatType& r, PointVec& dr, bool proposal_pos) const final
  {
    WorkFloatType min_separation = std::numeric_limits<WorkFloatType>::max();
    int index         = -1;
    if (proposal_pos)
    {
      for (int jat = 0; jat < source_count_; ++jat)
        if (temp_separation_[jat] < min_separation)
        {
          min_separation = temp_separation_[jat];
          index    = jat;
        }
      if (index >= 0)
      {
        r  = min_separation;
        dr = temp_shift_[index];
      }
    }
    else
    {
      for (int jat = 0; jat < source_count_; ++jat)
        if (separations_[iat][jat] < min_separation)
        {
          min_separation = separations_[iat][jat];
          index    = jat;
        }
      if (index >= 0)
      {
        r  = min_separation;
        dr = shifts_[iat][index];
      }
    }
    assert(index >= 0 && index < source_count_);
    return index;
  }

  const SeparationRow& distanceRowAt(int iel) const { return separations_[iel]; }

  virtual void batch_evalSeparations(const RefListWithHead<const SeparationTableAB>& sep_tables,
                            const RefListWithHead<const PositionStore>& pos_store_list,
                            DeviceVector& batch_separations,
                            PinnedByteStaging& offload_staging) const = 0;
};
}
#endif
