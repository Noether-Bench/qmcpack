

#ifndef SIMLIB_KSPACE_GRID_H
#define SIMLIB_KSPACE_GRID_H

#include "ConfigDefs.h"

namespace simlib
{
template<typename ELEM_TYPE>
class KSpaceGridT
{
public:
  using WorkFloat               = ELEM_TYPE;
  using HighPrecNumber       = MCTraits::FullReal;
  static constexpr int DIM = CORE_DIM;
  using SpatialLocation           = typename MCTypes<WorkFloat, DIM>::PointVec;
  using KIdxList               = std::vector<FixedVector<int, DIM>>;

private:
  HighPrecNumber cutoff_norm;

public:
  const std::vector<FixedVector<int, DIM>>& getKIdxList() const { return k_idx_; }

  const std::vector<SpatialLocation>& getCartKPoints() const { return recip_vecs_; }
  const std::vector<HighPrecNumber>& getKMagSquared() const { return norm_sq_; }

  const std::vector<int>& getShellOffsets() const { return shell_bounds; };

  const FixedVector<int, DIM + 1>& getIndexMax() const { return k_mesh_extent; }

  const SpatialLocation& getTwistVector() const { return twist_shift_; }

  int getOppositeIndex(int k) const;

  int getKPointCount() const { return num_pts; }

  void updateKGrid(const PeriodicCell& sim_cell,
                    HighPrecNumber kc,
                    unsigned ndim,
                    const SpatialLocation& k_twist = SpatialLocation(),
                    bool sphericalCut        = true);

private:
  int num_pts;

  FixedVector<int, DIM + 1> k_mesh_extent;
  SpatialLocation twist_shift_{};

  KIdxList k_idx_;
  std::vector<SpatialLocation> recip_vecs_;
  std::vector<HighPrecNumber> norm_sq_;
  std::vector<int> opp_index;
  std::vector<int> shell_bounds;

  void estimateIndexBounds(const PeriodicCell& sim_cell, unsigned ndim);
  void BuildKGrid(const PeriodicCell& sim_cell, const SpatialLocation& k_twist, bool sphericalCut);
};

using KSpaceGrid = KSpaceGridT<MCTraits::WorkFloatType>;

extern template class KSpaceGridT<double>;

}

#endif
