

#ifndef SIMLIB_COULOMB_SPLIT3D_H
#define SIMLIB_COULOMB_SPLIT3D_H

#include "FarField/PeriodicHandlerBase.h"
#include "precision_types.h"

namespace simlib
{
class CoulombSplit3D : public PeriodicHandlerBase
{
public:
  int periodicity_kind;
  fullPrecisionReal Spread;
  fullPrecisionReal CellMeasure;
  fullPrecisionReal CellArea;

  FixedVector<fullPrecisionReal, 4> ScaleCoeffs;
  std::vector<fullPrecisionReal> shellNorms;
  CoulombSplit3D(ParticleSystem& ref, fullPrecisionReal k_limit_in = -1.0) : PeriodicHandlerBase(k_limit_in)
  {
    PeriodicHandlerBase::HandlerName = "CoulombSplit3D";
    Spread = LR_recip_cutoff = ref.cellLattice().LR_recip_cutoff;
  }

  CoulombSplit3D(const CoulombSplit3D& aLR, ParticleSystem& ref);

  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override { return new CoulombSplit3D(*this, ref); }

  void initSplit(ParticleSystem& ref) override;

  void BuildPartition(ParticleSystem& ref, fullPrecisionReal ws_rad_in) override { initSplit(ref); }

  inline fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override { return erfc(r * Spread) * inv_radius; }

  inline fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override { return erf(r * Spread) / r; }

  inline fullPrecisionReal evaluateShortRangeKzero() const override
  {
    fullPrecisionReal v0 = M_PI / Spread / Spread / CellMeasure;
    return v0;
  }

  fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override;

  fullPrecisionReal evaluateLongRange_r0() const override { return 2.0 * Spread / std::sqrt(M_PI); }

  inline fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override
  {
    return -2.0 * Spread * std::exp(-Spread * Spread * r * r) / (std::sqrt(M_PI) * r) - erfc(Spread * r) * inv_radius * inv_radius;
  }

  inline fullPrecisionReal longDeriv(fullPrecisionReal r) const override
  {
    fullPrecisionReal inv_radius = 1.0 / r;
    return 2.0 * Spread * std::exp(-Spread * Spread * r * r) / (std::sqrt(M_PI) * r) - erf(Spread * r) * inv_radius * inv_radius;
  }

  void fillKernel(const KSpaceGrid& KGrid);

  void fillStrainKernel(const KSpaceGrid& KGrid)
  {
    FkStrainGrad.resize(KGrid.getCartKPoints().size());
    const std::vector<int>& shell_bounds(KGrid.getShellOffsets());
    ShellCount = shell_bounds.size() - 1;
    const auto& ksq = KGrid.getKMagSquared();
    for (int ks = 0, ki = 0; ks < ShellCount; ks++)
    {
      fullPrecisionReal uk = evalStrainKernel(std::sqrt(ksq[ki]));
      while (ki < shell_bounds[ks + 1] && ki < FkStrainGrad.size())
        FkStrainGrad[ki++] = uk;
    }
  }

  void fillKernelDeriv(const KSpaceGrid& KGrid)
  {
    const auto& kvec_cartesian = KGrid.getCartKPoints();
    fk_strain_tensor.resize(kvec_cartesian.size());
    const auto& ksq = KGrid.getKMagSquared();
    for (int ki = 0; ki < fk_strain_tensor.size(); ki++)
    {
      fk_strain_tensor[ki] = evaluateLongRangeStrainDeriv(kvec_cartesian[ki], std::sqrt(ksq[ki]));
    }
  }

  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateLongRangeStrainDeriv(FixedVector<coordRealType, CORE_DIM> k,
                                                            coordRealType k_norm) const override
  {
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
    SymmetricTensor<fullPrecisionReal, CORE_DIM> strain_derivative = 0;

    fullPrecisionReal Slope_r = shortDeriv(separation_norm, 1.0 / fullPrecisionReal(separation_norm)) / fullPrecisionReal(separation_norm);

    for (int row_axis = 0; row_axis < CORE_DIM; row_axis++)
    {
      for (int col_axis = row_axis; col_axis < CORE_DIM; col_axis++)
      {
        strain_derivative(row_axis, col_axis) = r[row_axis] * r[col_axis] * Slope_r;
      }
    }

    return strain_derivative;
  }

  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateShortRangeKzeroStrainDeriv() const override
  {
    fullPrecisionReal v0 = -M_PI / Spread / Spread / CellMeasure;
    SymmetricTensor<fullPrecisionReal, CORE_DIM> accum_stress;
    for (int i = 0; i < CORE_DIM; i++)
      accum_stress(i, i) = v0;

    return accum_stress;
  }

  inline fullPrecisionReal evaluateLongRangeOriginStrainDeriv(int i, int j) const { return 0.0; }

  inline SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateLongRangeOriginStrainDeriv() const override
  {
    SymmetricTensor<fullPrecisionReal, CORE_DIM> accum_stress;
    return accum_stress;
  }

private:
  inline fullPrecisionReal evalStrainKernel(fullPrecisionReal k) const
  {
    fullPrecisionReal norm  = 4.0 * M_PI / CellMeasure;
    fullPrecisionReal denom = 4.0 * Spread * Spread;
    fullPrecisionReal k2    = k * k;
    return norm * std::exp(-k2 / denom) / k2;
  }

  inline fullPrecisionReal evalStrainKernelDeriv(fullPrecisionReal k) const
  {
    fullPrecisionReal norm   = 4.0 * M_PI / CellMeasure;
    fullPrecisionReal denom  = 4.0 * Spread * Spread;
    fullPrecisionReal sigmaSquared = Spread * Spread;
    fullPrecisionReal k2     = k * k;
    return -norm * std::exp(-k2 / denom) * (denom + k2) / (k * k2 * 2.0 * sigmaSquared);
  }
};
}
#endif
