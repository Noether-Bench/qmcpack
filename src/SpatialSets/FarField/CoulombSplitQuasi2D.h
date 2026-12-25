
#ifndef SIMLIB_COULOMB_SPLIT_QUASI2D_H
#define SIMLIB_COULOMB_SPLIT_QUASI2D_H

#include "SpatialSets/FarField/PeriodicHandlerBase.h"

namespace simlib
{
class CoulombSplitQuasi2D : public PeriodicHandlerBase
{
public:
  CoulombSplitQuasi2D(ParticleSystem& ref, fullPrecisionReal k_limit_in=-1.0);

  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override { return new CoulombSplitQuasi2D(*this); }

  inline fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override { return erfc(alpha*r) * inv_radius; }
  inline fullPrecisionReal evaluateLongRange_r0() const override { return 2.0 * alpha / std::sqrt(M_PI); }

  inline fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override { return erf(alpha*r) / r; }
  inline fullPrecisionReal evaluateShortRangeKzero() const override { return slab_short_zero(0)/plane_area; }
  void fillKernel(const KSpaceGrid& KGrid);

  fullPrecisionReal evaluate_slab_origin(const std::vector<int>& shell_bounds) const override;
  fullPrecisionReal evaluate_slab_potential(const PeriodicCell& box_lattice,
                          const KSpaceGrid& kpoint_table,
                          const SoaStorage<coordRealType, CORE_DIM>& dr,
                          size_t pair_displacement_total,
                          const coordRealType* restrict pair_charges,
                          ModePhaseTable<CORE_DIM, 64, coordRealType>& phase_table_1d) const override;

  void initSplit(ParticleSystem& ref) override {}
  virtual fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override
  {
    throw std::runtime_error("Quasi2D Ewald vlr_k not implemented");
  }
  inline fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    throw std::runtime_error("Quasi2D Ewald sr derivative not implemented");
  }
  inline fullPrecisionReal longDeriv(fullPrecisionReal r) const override
  {
    throw std::runtime_error("Quasi2D Ewald lr derivative not implemented");
  }
  void BuildPartition(ParticleSystem& ref, fullPrecisionReal ws_rad_in) override { initSplit(ref); }
private:
  fullPrecisionReal alpha;
  fullPrecisionReal plane_area;
  std::vector<fullPrecisionReal> shell_norms;
  fullPrecisionReal slabKernel(fullPrecisionReal z, fullPrecisionReal k) const;
  fullPrecisionReal slabLogTerm(fullPrecisionReal z, fullPrecisionReal k) const;
  fullPrecisionReal slab_short_zero(fullPrecisionReal z) const;
};
}
#endif
