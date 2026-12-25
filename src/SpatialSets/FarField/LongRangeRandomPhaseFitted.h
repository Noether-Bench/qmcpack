

#ifndef SIMLIB_LONG_RANGE_RANDOM_PHASE_FITTED_H
#define SIMLIB_LONG_RANGE_RANDOM_PHASE_FITTED_H

#include "FarField/PeriodicHandlerBase.h"
#include "FarField/OptimalKnotBasis.h"
#include "FarField/PeriodicPartition.h"

namespace simlib
{
template<class KernelType, class BasisType = OptimalKnotBasis>
struct LongRangeRandomPhaseFitted : public PeriodicHandlerBase
{
  DECLARE_PRECISION_TYPES

  using LatticeType   = PeriodicCell;
  using RangeSplitBasis = BasisType;

  bool NeedsSetup;
  fullPrecisionReal rs;
  fullPrecisionReal kc;
  RangeSplitBasis BreakupRef;
  KernelType pairEvalFn;

  LongRangeRandomPhaseFitted(ParticleSystem& ref, fullPrecisionReal k_limit_in = -1.0)
      : PeriodicHandlerBase(k_limit_in), NeedsSetup(true), BreakupRef(ref.cellLattice())
  {
    PeriodicHandlerBase::HandlerName = "LongRangeRandomPhaseFitted";
    pairEvalFn.reset(ref);
  }


  LongRangeRandomPhaseFitted(const LongRangeRandomPhaseFitted& aLR, ParticleSystem& ref)
      : PeriodicHandlerBase(aLR), NeedsSetup(true), BreakupRef(aLR.BreakupRef, ref.cellLattice())
  {
    pairEvalFn.reset(ref);
    fillKernel(ref.getSystemCell().getKVectors());
  }

  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override
  {
    return new LongRangeRandomPhaseFitted<KernelType, BasisType>(*this, ref);
  }

  void initSplit(ParticleSystem& ref) override
  {
    PrepareFitBasis(ref.cellLattice(), 1);
    fillKernel(ref.getSystemCell().getKVectors());
    real_radius = BreakupRef.get_cutoff();
  }

  void BuildPartition(ParticleSystem& ref, fullPrecisionReal seitz_radius) override
  {
    if (seitz_radius > 0)
      rs = seitz_radius;
    else
      rs = std::pow(3.0 / 4.0 / M_PI * ref.cellLattice().CellMeasure / static_cast<fullPrecisionReal>(ref.particleCount()), 1.0 / 3.0);
    pairEvalFn.reset(ref, rs);
    PrepareFitBasis(ref.cellLattice(), 1);
    fillKernel(ref.getSystemCell().getKVectors());
    real_radius = BreakupRef.get_cutoff();
  }

  inline fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    fullPrecisionReal v = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      v += param_vec[n] * BreakupRef.h(n, r);
    return v;
  }

  inline fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    fullPrecisionReal df = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      df += param_vec[n] * BreakupRef.slope_dr(n, r);
    return df;
  }

  inline fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override
  {
    fullPrecisionReal vk = 0.0;
    return vk;
  }

  inline fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override { return -1.0 * evalRemain(k); }

private:
  inline fullPrecisionReal evalRemain(fullPrecisionReal k) const
  {
    fullPrecisionReal Residual = pairEvalFn.Fk(k, BreakupRef.get_cutoff());
    for (int n = 0; n < BreakupRef.BasisDimension(); n++)
      Residual += param_vec[n] * BreakupRef.c(n, k);
    return Residual;
  }

  inline fullPrecisionReal evalRaw(fullPrecisionReal k) const
  {
    return pairEvalFn.Xk(k, BreakupRef.get_cutoff());
  }

  void PrepareFitBasis(const LatticeType& ref, int FunctionCount)
  {
    BreakupRef.set_cell_lattice(ref);
    int KnotCount(15);
    BreakupRef.set_KnotCount(KnotCount);
    BreakupRef.set_cutoff(ref.real_radius);
    PeriodicPartition<BasisType> range_splitter(BreakupRef);
    kc = (LR_recip_cutoff < 0) ? ref.LR_recip_cutoff : LR_recip_cutoff;
    fullPrecisionReal kspace_cutoff = (30.0) * 2 * M_PI * std::pow(BreakupRef.get_cell_volume(), -1.0 / 3.0);
    fullPrecisionReal max_cutoff(6000.0 / ref.real_radius);
    ShellCount = static_cast<int>(range_splitter.PrepareKVectors(kc, kspace_cutoff, max_cutoff));
    if (NeedsSetup)
    {
      run_log() << " finding kc:  " << ref.LR_recip_cutoff << " , " << LR_recip_cutoff << std::endl;
      run_log() << "  LRBreakp parameter Kc =" << kc << std::endl;
      run_log() << "    Continuum approximation in k = [" << kspace_cutoff << "," << max_cutoff << ")" << std::endl;
      NeedsSetup = false;
    }
    fillRaw(range_splitter.KGrid);
    param_vec.resize(BreakupRef.BasisDimension());
    range_splitter.FitPartition(Fk.data(), param_vec.data());
  }

  void fillRaw(std::vector<FixedVector<fullPrecisionReal, 2>>& KGrid)
  {
    Fk.resize(KGrid.size());
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k = KGrid[ki][0];
      Fk[ki]      = evalRaw(k);
    }
  }

  void fillKernel(const KSpaceGrid& KGrid)
  {
    Fk.resize(KGrid.getCartKPoints().size());
    const std::vector<int>& shell_bounds(KGrid.getShellOffsets());
    if (ShellCount >= shell_bounds.size())
      ShellCount = shell_bounds.size() - 1;
    Shell_kernel.resize(ShellCount);
    for (int ks = 0, ki = 0; ks < Shell_kernel.size(); ks++)
    {
      fullPrecisionReal k  = std::pow(KGrid.getKMagSquared()[ki], 0.5);
      fullPrecisionReal uk = -1.0 * evalRemain(k);
      Shell_kernel[ks]  = uk;
      while (ki < KGrid.getShellOffsets()[ks + 1] && ki < Fk.size())
        Fk[ki++] = uk;
    }
  }
};
}
#endif
