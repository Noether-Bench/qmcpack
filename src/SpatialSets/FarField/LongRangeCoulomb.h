

#ifndef SIMLIB_LONG_RANGE_COULOMB_FITTED_H
#define SIMLIB_LONG_RANGE_COULOMB_FITTED_H

#include "FarField/PeriodicHandlerBase.h"
#include "FarField/PiecewiseShortRangeCoulombBasis.h"
#include "FarField/PeriodicPartition.h"
#include "CoreContainers/CoreMatrix.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include "MathKernels/Radial/RadialLinearSpline.h"

#include <sstream>
#include <string>

namespace simlib
{
template<class KernelType, class BasisType = PiecewiseShortRangeCoulombBasis>
class LongRangeCoulomb : public PeriodicHandlerBase
{
public:
  using LatticeType   = PeriodicCell;
  using RangeSplitBasis = BasisType;
  using GridBaseAlias         = UniformGrid<fullPrecisionReal>;

  bool NeedsSetup;
  fullPrecisionReal rs;
  RangeSplitBasis BreakupRef;
  KernelType pairEvalFn;

  std::vector<fullPrecisionReal> fourier_copy;


  LongRangeCoulomb(ParticleSystem& ref, fullPrecisionReal k_limit_in = -1.0)
      : PeriodicHandlerBase(k_limit_in), NeedsSetup(true), BreakupRef(ref.getLongRangeBox())

  {
    PeriodicHandlerBase::HandlerName = "LongRangeCoulomb";
    pairEvalFn.reset(ref);
  }

  ~LongRangeCoulomb() override {}

  LongRangeCoulomb(const LongRangeCoulomb& aLR, ParticleSystem& ref)
      : PeriodicHandlerBase(aLR), NeedsSetup(true), BreakupRef(aLR.BreakupRef, ref.getLongRangeBox())
  {}

  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override
  {
    LongRangeCoulomb* tmp = new LongRangeCoulomb<KernelType, BasisType>(*this, ref);
    return tmp;
  }

  void initSplit(ParticleSystem& ref) override
  {
    PrepareFitBasis(ref.getLongRangeBox(), 1);
    fillGradResidual(ref.getSystemCell().getKVectors());
    real_radius = BreakupRef.get_cutoff();
  }

  void BuildPartition(ParticleSystem& ref, fullPrecisionReal seitz_radius) override
  {
    rs = seitz_radius;
    pairEvalFn.reset(ref, rs);
    PrepareFitBasis(ref.getLongRangeBox(), 1);
    fillGradResidual(ref.getSystemCell().getKVectors());
    real_radius = BreakupRef.get_cutoff();
  }

  inline fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    fullPrecisionReal v = BreakupRef.f(r, grad_coefs);
    return v;
  }

  inline fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override { return evalResidual(k); }

  inline fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    fullPrecisionReal df = BreakupRef.radial_deriv(r, grad_coefs);
    return df;
  }

  inline fullPrecisionReal realSpaceDf_strain(fullPrecisionReal r, fullPrecisionReal inv_radius) const
  {
    RUN_ABORT("Stresses not supported yet\n");
    fullPrecisionReal df = BreakupRef.radial_deriv(r, strain_coefs);
    return df;
  }

  inline fullPrecisionReal longDeriv(fullPrecisionReal r) const override
  {
    fullPrecisionReal lr = pairEvalFn.df(r) - shortDeriv(r, 1.0 / r);
    return lr;
  }
  inline fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override
  {
    fullPrecisionReal v = 0.0;
    v           = pairEvalFn(r, 1.0 / r) - tally_walker_energies(r, 1.0 / r);
    return v;
  }

  inline fullPrecisionReal evaluateShortRangeKzero() const override
  {
    fullPrecisionReal v0 = 0.0;
    for (int n = 0; n < param_vec.size(); n++)
      v0 += param_vec[n] * BreakupRef.radialInt(n);
    return v0 * 2.0 * TWO_PI_RAD / BreakupRef.get_cell_volume();
  }


  inline fullPrecisionReal evaluateLongRange_r0() const override
  {
    fullPrecisionReal v0 = 0.0;
    return v0;
  }

  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateLongRangeStrainDeriv(FixedVector<coordRealType, CORE_DIM> k,
                                                            coordRealType k_norm) const override
  {
    RUN_ABORT("Stresses not supported yet\n");
    SymmetricTensor<fullPrecisionReal, CORE_DIM> strain_derivative = 0;
    for (int row_axis = 0; row_axis < CORE_DIM; row_axis++)
      for (int col_axis = row_axis; col_axis < CORE_DIM; col_axis++)
      {
        strain_derivative(row_axis, col_axis) =
            -evalStrainKernelDeriv(k_norm) * k[row_axis] * k[col_axis] / k_norm;
        if (row_axis == col_axis)
          strain_derivative(row_axis, col_axis) -= evalStrainKernel(k_norm);
      }
    return strain_derivative;
  }


  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateShortRangeStrainDeriv(FixedVector<coordRealType, CORE_DIM> r,
                                                            coordRealType separation_norm) const override
  {
    RUN_ABORT("Stresses not supported yet\n");
    SymmetricTensor<fullPrecisionReal, CORE_DIM> strain_derivative = 0;

    fullPrecisionReal Slope_r = realSpaceDf_strain(separation_norm, 1.0 / fullPrecisionReal(separation_norm)) / fullPrecisionReal(separation_norm);

    for (int row_axis = 0; row_axis < CORE_DIM; row_axis++)
    {
      for (int col_axis = row_axis; col_axis < CORE_DIM; col_axis++)
        strain_derivative(row_axis, col_axis) = r[row_axis] * r[col_axis] * Slope_r;
    }
    return strain_derivative;
  }

  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateShortRangeKzeroStrainDeriv() const override
  {
    RUN_ABORT("Stresses not supported yet\n");
    fullPrecisionReal v0   = 0.0;
    fullPrecisionReal norm = 2.0 * TWO_PI_RAD / BreakupRef.get_cell_volume();

    for (int n = 0; n < param_vec.size(); n++)
      v0 += strain_coefs[n] * BreakupRef.radialInt(n);

    v0 *= -norm;
    SymmetricTensor<fullPrecisionReal, CORE_DIM> accum_stress;
    for (int i = 0; i < CORE_DIM; i++)
      accum_stress(i, i) = v0;

    return accum_stress;
  }

  inline fullPrecisionReal evaluateLongRangeOriginStrainDeriv(int i, int j) const
  {
    RUN_ABORT("Stresses not supported yet\n");
    return 0.0;
  }

  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateLongRangeOriginStrainDeriv() const override
  {
    RUN_ABORT("Stresses not supported yet\n");
    SymmetricTensor<fullPrecisionReal, CORE_DIM> accum_stress;
    return accum_stress;
  }

private:
  inline fullPrecisionReal evalResidual(fullPrecisionReal k) const
  {
    fullPrecisionReal Residual = pairEvalFn.Vk(k) - BreakupRef.fk(k, param_vec);
    return Residual;
  }
  inline fullPrecisionReal evalGradResidual(fullPrecisionReal k) const
  {
    fullPrecisionReal Residual = pairEvalFn.Vk(k) - BreakupRef.fk(k, grad_coefs);
    return Residual;
  }
  inline fullPrecisionReal evalStrainKernel(fullPrecisionReal k) const
  {
    RUN_ABORT("Stresses not supported yet\n");
    fullPrecisionReal Residual = pairEvalFn.Vk(k) - BreakupRef.fk(k, strain_coefs);
    return Residual;
  }

  inline fullPrecisionReal evalStrainKernelDeriv(fullPrecisionReal k) const
  {
    RUN_ABORT("Stresses not supported yet\n");
    fullPrecisionReal dFourier_dk = pairEvalFn.kernel_deriv(k) - BreakupRef.kspace_deriv(k, strain_coefs);
    return dFourier_dk;
  }

  void PrepareFitBasis(const LatticeType& ref, int FunctionCount)
  {
    BreakupRef.set_cell_lattice(ref);
    int KnotCount(17);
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
      run_log() << "\nPerforming Optimized Splitting with Short Range Electrostatic Basis\n";
      run_log() << " finding kc:  " << ref.LR_recip_cutoff << " , " << LR_recip_cutoff << std::endl;
      run_log() << "  LRBreakp parameter Kc =" << kc << std::endl;
      run_log() << "    Continuum approximation in k = [" << kspace_cutoff << "," << max_cutoff << ")" << std::endl;
      NeedsSetup = false;
    }
    fillTable(range_splitter.KGrid);
    int BasisCount = BreakupRef.BasisDimension();
    grad_coefs.resize(BasisCount);



    Vector<fullPrecisionReal> free_coef_flags;

    free_coef_flags.resize(BasisCount);
    for (int i = 0; i < BasisCount; i++)
      free_coef_flags[i] = 1;


    grad_coefs[0]      = 1.0;
    free_coef_flags[0] = 0;

    grad_coefs[1]      = 0.0;
    free_coef_flags[1] = 0;

    grad_coefs[2]      = 0.0;
    free_coef_flags[2] = 0.0;

    grad_coefs[BasisCount - 1]      = 0.0;
    free_coef_flags[BasisCount - 1] = 0;


    grad_coefs[BasisCount - 2]      = 0.0;
    free_coef_flags[BasisCount - 2] = 0;

    grad_coefs[BasisCount - 3]      = 0.0;
    free_coef_flags[BasisCount - 3] = 0;


    Vector<fullPrecisionReal> fit_residual(3);
    fullPrecisionReal grad_fit_deviation = 0;
    grad_fit_deviation           = range_splitter.FitGradPartition(Fkg.data(), grad_coefs.data(), free_coef_flags.data());
    std::ios_base::fmtflags run_log_saved_flags(run_log().flags());
    run_log() << std::scientific;
    run_log().precision(5);

    run_log() << "    LR per_ion_gradient function chi^2 = " << grad_fit_deviation << std::endl;

    run_log().flags(run_log_saved_flags);
  }


  void fillTable(std::vector<FixedVector<fullPrecisionReal, 2>>& KGrid)
  {
    Fk.resize(KGrid.size());
    Fkg.resize(KGrid.size());
    for (int ki = 0; ki < KGrid.size(); ki++)
    {
      fullPrecisionReal k = KGrid[ki][0];
      Fkg[ki] = pairEvalFn.Vk(k);
    }
  }

  void fillResidual(KSpaceGrid& KGrid)
  {
    Fk.resize(KGrid.getCartKPoints().size());
    const std::vector<int>& shell_bounds(KGrid.getShellOffsets());
    if (ShellCount >= shell_bounds.size())
      ShellCount = shell_bounds.size() - 1;
    Shell_kernel.resize(ShellCount);
    const auto& ksq = KGrid.getKMagSquared();
    for (int ks = 0, ki = 0; ks < Shell_kernel.size(); ks++)
    {
      fullPrecisionReal uk = evalResidual(std::sqrt(ksq[ki]));
      Shell_kernel[ks]  = uk;
      while (ki < shell_bounds[ks + 1] && ki < Fk.size())
        Fk[ki++] = uk;
    }
  }
  void fillGradResidual(const KSpaceGrid& KGrid)
  {
    const auto& kvec_cartesian = KGrid.getCartKPoints();
    Fkg.resize(kvec_cartesian.size());

    Fk.resize(kvec_cartesian.size());
    const std::vector<int>& shell_bounds(KGrid.getShellOffsets());
    if (ShellCount >= shell_bounds.size())
      ShellCount = shell_bounds.size() - 1;

    const auto& ksq = KGrid.getKMagSquared();
    for (int ks = 0, ki = 0; ks < ShellCount; ks++)
    {
      fullPrecisionReal uk = evalGradResidual(std::sqrt(ksq[ki]));

      while (ki < shell_bounds[ks + 1] && ki < Fkg.size())
        Fkg[ki++] = uk;
    }
    Fk = Fkg;
  }

  void fillStrainKernel(KSpaceGrid& KGrid)
  {
    RUN_ABORT("Stresses not supported yet\n");
    FkStrainGrad.resize(KGrid.getCartKPoints().size());
    const std::vector<int>& shell_bounds(KGrid.getShellOffsets());
    if (ShellCount >= shell_bounds.size())
      ShellCount = shell_bounds.size() - 1;
    const auto& ksq = KGrid.getKMagSquared();
    for (int ks = 0, ki = 0; ks < ShellCount; ks++)
    {
      fullPrecisionReal uk = evalStrainKernel(std::sqrt(ksq[ki]));
      while (ki < shell_bounds[ks + 1] && ki < FkStrainGrad.size())
        FkStrainGrad[ki++] = uk;
    }
  }
  void fillKernelDeriv(KSpaceGrid& KGrid)
  {
    throw std::runtime_error("Stresses not supported yet\n");

  }
};
}
#endif
