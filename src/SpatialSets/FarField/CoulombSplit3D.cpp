

#include "CoulombSplit3D.h"

namespace simlib
{
void CoulombSplit3D::initSplit(ParticleSystem& ref)
{
  periodicity_kind = ref.cellLattice().periodicity_kind;
  real_radius         = ref.cellLattice().real_radius;
  LR_recip_cutoff         = ref.cellLattice().LR_recip_cutoff;


  Spread = std::sqrt(LR_recip_cutoff / (2.0 * real_radius));
  run_log() << "  Spread=" << Spread << std::endl;
  CellMeasure     = ref.cellLattice().CellMeasure;
  ScaleCoeffs = 0.0;
  fillKernel(ref.getSystemCell().getKVectors());
  fillStrainKernel(ref.getSystemCell().getKVectors());
  fillKernelDeriv(ref.getSystemCell().getKVectors());
}

CoulombSplit3D::CoulombSplit3D(const CoulombSplit3D& aLR, ParticleSystem& ref)
    : PeriodicHandlerBase(aLR), Spread(aLR.Spread), CellMeasure(aLR.CellMeasure), CellArea(aLR.CellArea), ScaleCoeffs(aLR.ScaleCoeffs)
{
  periodicity_kind = aLR.periodicity_kind;
}

void CoulombSplit3D::fillKernel(const KSpaceGrid& KGrid)
{
  const auto& kvec_cartesian = KGrid.getCartKPoints();
  Fk.resize(kvec_cartesian.size());
  Fkg.resize(kvec_cartesian.size());
  const std::vector<int>& shell_bounds(KGrid.getShellOffsets());

  ShellCount = shell_bounds.size() - 1;

  Shell_kernel.resize(ShellCount);
  shellNorms.resize(ShellCount);
  fullPrecisionReal gauss_exp = 1.0 / (4 * Spread * Spread);
  fullPrecisionReal recip_norm  = 4 * M_PI / CellMeasure;
  const auto ksq = KGrid.getKMagSquared();
  for (int ks = 0, ki = 0; ks < Shell_kernel.size(); ks++)
  {
    fullPrecisionReal t2e = ksq[ki] * gauss_exp;
    fullPrecisionReal uk  = recip_norm * std::exp(-t2e) / ksq[ki];
    Shell_kernel[ks]   = uk;
    while (ki < shell_bounds[ks + 1] && ki < Fk.size())
      Fk[ki++] = uk;
  }

  for (int ki = 0; ki < Fk.size(); ki++)
    Fkg[ki] = Fk[ki];

  ScaleCoeffs[3] = 0.0;
  run_log().flush();
}

CoulombSplit3D::fullPrecisionReal CoulombSplit3D::evaluate_kspace_potential(fullPrecisionReal k) const
{
  fullPrecisionReal gauss_exp = 1.0 / (4 * Spread * Spread);
  fullPrecisionReal recip_norm  = 4 * M_PI / CellMeasure;
  fullPrecisionReal k2     = k * k;
  return recip_norm * std::exp(-k2 * gauss_exp) / k2;
}

}
