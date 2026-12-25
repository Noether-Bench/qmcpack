
#ifndef SIMLIB_COULOMB_SPLIT2D_H
#define SIMLIB_COULOMB_SPLIT2D_H

#include "SpatialSets/FarField/PeriodicHandlerBase.h"

namespace simlib
{
class CoulombSplit2D : public PeriodicHandlerBase
{
public:
  CoulombSplit2D(ParticleSystem& ref, fullPrecisionReal k_limit_in=-1.0);

  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override { return new CoulombSplit2D(*this); }

  inline fullPrecisionReal evaluateLongRange_r0() const override { return 2.0 * alpha / std::sqrt(M_PI); }

  inline fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override { return erf(alpha*r) / r; }

  inline fullPrecisionReal evaluateShortRangeKzero() const override { return 2.0 * std::sqrt(M_PI) / (alpha*plane_area); }

  inline fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override { return erfc(alpha*r) * inv_radius; }
  void fillKernel(const KSpaceGrid& KGrid);

  virtual fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override
  {
    throw std::runtime_error("2D Ewald vlr_k not implemented");
  }
  inline fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    throw std::runtime_error("2D Ewald sr derivative not implemented");
  }
  inline fullPrecisionReal longDeriv(fullPrecisionReal r) const override
  {
    throw std::runtime_error("2D Ewald lr derivative not implemented");
  }
  void initSplit(ParticleSystem& ref) override {}
  void BuildPartition(ParticleSystem& ref, fullPrecisionReal ws_rad_in) override { initSplit(ref); }
private:
  fullPrecisionReal alpha;
  fullPrecisionReal plane_area;
};
}
#endif
