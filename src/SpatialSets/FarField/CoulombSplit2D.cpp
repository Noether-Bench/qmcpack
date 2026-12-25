
#include "SpatialSets/FarField/CoulombSplit2D.h"

namespace simlib
{

CoulombSplit2D::CoulombSplit2D(ParticleSystem& ref, fullPrecisionReal k_limit_in)
  : PeriodicHandlerBase(k_limit_in)
{
  if (ref.cellLattice().ndim != 2)
    throw std::runtime_error("2D Ewald requires 2D Lattice");
  real_radius = ref.cellLattice().real_radius;
  LR_recip_cutoff = ref.cellLattice().LR_recip_cutoff;
  alpha = std::sqrt(LR_recip_cutoff/2.0/real_radius);
  plane_area = ref.cellLattice().CellMeasure/ref.cellLattice().R(2,2);
  run_log() << "    alpha = " << alpha << " plane_area = " << plane_area << std::endl;
  fillKernel(ref.getSystemCell().getKVectors());
}

void CoulombSplit2D::fillKernel(const KSpaceGrid& KGrid)
{
  const fullPrecisionReal recip_norm = 2.0*M_PI / plane_area;
  const fullPrecisionReal inv_2alpha = 1.0 / (2.0*alpha);
  fullPrecisionReal k_norm, uk;

  Fk.resize(KGrid.getCartKPoints().size());
  const auto& shell_bounds = KGrid.getShellOffsets();
  ShellCount = shell_bounds.size() - 1;
  Shell_kernel.resize(ShellCount);

  const auto& ksq = KGrid.getKMagSquared();
  for (int ks = 0, ki = 0; ks < Shell_kernel.size(); ks++)
  {
    k_norm = std::sqrt(ksq[ki]);
    uk = recip_norm * erfc(inv_2alpha*k_norm)/k_norm;
    Shell_kernel[ks] = uk;
    while (ki < shell_bounds[ks + 1] && ki < Fk.size())
      Fk[ki++] = uk;
  }
}

}
