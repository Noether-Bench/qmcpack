

#ifndef SIMLIB_LONG_RANGE_FITTED_H
#define SIMLIB_LONG_RANGE_FITTED_H
#include "precision_types.h"
#include "FarField/PeriodicHandlerBase.h"
#include "FarField/OptimalKnotBasis.h"
#include "FarField/PeriodicPartition.h"
#include "CoreContainers/CoreMatrix.h"

namespace simlib
{
template<class KernelType, class BasisType = OptimalKnotBasis>
class LongRangeFitted : public PeriodicHandlerBase
{
public:
  using LatticeType   = PeriodicCell;
  using RangeSplitBasis = BasisType;

  bool NeedsSetup;
  fullPrecisionReal rs;
  RangeSplitBasis BreakupRef;
  KernelType pairEvalFn;


  LongRangeFitted(ParticleSystem& ref, fullPrecisionReal k_limit_in = -1.0) : PeriodicHandlerBase(k_limit_in), NeedsSetup(true), BreakupRef(ref.getLongRangeBox())
  {
    PeriodicHandlerBase::HandlerName = "LongRangeFitted";
    pairEvalFn.reset(ref);
  }


  LongRangeFitted(const LongRangeFitted& aLR, ParticleSystem& ref)
      : PeriodicHandlerBase(aLR), NeedsSetup(true), BreakupRef(aLR.BreakupRef, ref.getLongRangeBox())
  {
    pairEvalFn.reset(ref);
  }

  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override
  {
    return new LongRangeFitted<KernelType, BasisType>(*this, ref);
  }

  void initSplit(ParticleSystem& ref) override
  {
    PrepareFitBasis(ref.getLongRangeBox(), 1);
    fillKernel(ref.getSystemCell().getKVectors());
    real_radius = BreakupRef.get_cutoff();
  }

  void BuildPartition(ParticleSystem& ref, fullPrecisionReal seitz_radius) override
  {
    rs = seitz_radius;
    pairEvalFn.reset(ref, rs);
    PrepareFitBasis(ref.getLongRangeBox(), 1);
    fillKernel(ref.getSystemCell().getKVectors());
    real_radius = BreakupRef.get_cutoff();
  }

  inline fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    fullPrecisionReal v = 0.0;
    if (r >= real_radius)
      return v;
    v = pairEvalFn(r, inv_radius);
    for (int n = 0; n < param_vec.size(); n++)
      v -= param_vec[n] * BreakupRef.h(n, r);
    return v;
  }

  inline fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    RUN_ABORT("LongRangeFitted::srDF not implemented (missing grad_coefs)");
    fullPrecisionReal df = 0.0;
    if (r >= real_radius)
      return df;
    df = pairEvalFn.df(r);
    for (int n = 0; n < param_vec.size(); n++)
      df -= grad_coefs[n] * BreakupRef.slope_dr(n, r);
    return df;
  }

  inline fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override { return evalRemain(k); }


  inline fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override
  {
    fullPrecisionReal v = 0.0;
    if (r >= real_radius)
      return pairEvalFn(r, 1. / r);
    for (int n = 0; n < param_vec.size(); n++)
      v += param_vec[n] * BreakupRef.h(n, r);
    return v;
  }

  inline fullPrecisionReal longDeriv(fullPrecisionReal r) const override
  {
    RUN_ABORT("LongRangeFitted::lrDF not implemented (missing grad_coefs)");
    fullPrecisionReal dv = 0.0;
    if (r < real_radius)
    {
      for (int n = 0; n < param_vec.size(); n++)
        dv += grad_coefs[n] * BreakupRef.slope_dr(n, r);
    }
    else
      dv = pairEvalFn.df(r);

    return dv;
  }


  inline fullPrecisionReal evaluateShortRangeKzero() const override
  {
    fullPrecisionReal v0 = pairEvalFn.antiderivative_r(BreakupRef.get_cutoff());
    for (int n = 0; n < param_vec.size(); n++)
      v0 -= param_vec[n] * BreakupRef.radialInt(n);
    return v0 * 2.0 * TWO_PI_RAD / BreakupRef.get_cell_volume();
  }

  inline fullPrecisionReal evaluateLongRange_r0() const override
  {
    fullPrecisionReal v0 = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      v0 += param_vec[n] * BreakupRef.h(n, 0.0);
    return v0;
  }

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
    fullPrecisionReal kc = (LR_recip_cutoff < 0) ? ref.LR_recip_cutoff : LR_recip_cutoff;
    LR_recip_cutoff        = kc;
    fullPrecisionReal kspace_cutoff = 60 * M_PI * std::pow(BreakupRef.get_cell_volume(), -1.0 / 3.0);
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

    fullPrecisionReal fit_residual(0.0);
    fit_residual = range_splitter.FitPartition(Fk.data(), param_vec.data());
    std::ios_base::fmtflags run_log_saved_flags(run_log().flags());
    run_log() << std::scientific;
    run_log().precision(5);
    run_log() << "\n   LR Splitting chi^2 = " << fit_residual << std::endl;

    run_log().flags(run_log_saved_flags);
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
      fullPrecisionReal uk = evalRemain(std::sqrt(KGrid.getKMagSquared()[ki]));
      Shell_kernel[ks]  = uk;
      while (ki < shell_bounds[ks + 1] && ki < Fk.size())
        Fk[ki++] = uk;
    }
  }
};
}
#endif
