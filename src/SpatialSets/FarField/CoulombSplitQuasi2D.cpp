
#include "SpatialSets/FarField/CoulombSplitQuasi2D.h"
#include <numeric>

namespace simlib
{

CoulombSplitQuasi2D::CoulombSplitQuasi2D(ParticleSystem& ref, fullPrecisionReal k_limit_in)
  : PeriodicHandlerBase(k_limit_in)
{
  if (ref.cellLattice().periodicity_kind != CELL_SLAB)
    throw std::runtime_error("Quasi2D Ewald requires ppn boundary.");
  real_radius = ref.cellLattice().real_radius;
  LR_recip_cutoff = ref.cellLattice().LR_recip_cutoff;
  alpha = std::sqrt(LR_recip_cutoff/2.0/real_radius);
  plane_area = ref.cellLattice().CellMeasure/ref.cellLattice().R(2,2);
  run_log() << "    alpha = " << alpha << " plane_area = " << plane_area << std::endl;
  fillKernel(ref.getSystemCell().getKVectors());
}

CoulombSplitQuasi2D::fullPrecisionReal CoulombSplitQuasi2D::evaluate_slab_origin(const std::vector<int>& shell_bounds) const
{
  fullPrecisionReal vk = -slab_short_zero(0.0) / plane_area;
  for (int ks = 0; ks < ShellCount; ++ks)
  {
    const fullPrecisionReal u = static_cast<fullPrecisionReal>(shell_bounds[ks + 1] - shell_bounds[ks]);
    vk += u * Shell_kernel[ks] * slabKernel(0.0, shell_norms[ks]);
  }
  return vk;
}

CoulombSplitQuasi2D::fullPrecisionReal CoulombSplitQuasi2D::evaluate_slab_potential(
    const PeriodicCell& box_lattice,
    const KSpaceGrid& kpoint_table,
    const SoaStorage<coordRealType, CORE_DIM>& dr,
    size_t pair_displacement_total,
    const coordRealType* restrict pair_charges,
    ModePhaseTable<CORE_DIM, 64, coordRealType>& phase_table_1d) const
{
  for (int d = 0; d < CORE_DIM; ++d)
    assert(kpoint_table.getTwistVector()[d] == 0 && "evaluate_slab_potential requires zero twist for minimum-image displacements");

  const auto& shell_bounds          = kpoint_table.getShellOffsets();
  const auto& k_idx            = kpoint_table.getKIdxList();
  constexpr size_t block_size = 64;
  alignas(MC_SIMD_ALIGNMENT) coordRealType cr[block_size];
  alignas(MC_SIMD_ALIGNMENT) coordRealType ci[block_size];
  alignas(MC_SIMD_ALIGNMENT) fullPrecisionReal vk[block_size];
  alignas(MC_SIMD_ALIGNMENT) fullPrecisionReal shell_accum[block_size];
  const coordRealType* restrict z_disp = dr.data(CORE_DIM - 1);
  fullPrecisionReal total                 = 0.0;

  for (size_t jb = 0; jb < pair_displacement_total; jb += block_size)
  {
    const size_t nb = std::min(block_size, pair_displacement_total - jb);
    phase_table_1d.accel_ops(box_lattice, dr, jb, nb);
    for (size_t p = 0; p < nb; ++p)
      vk[p] = -slab_short_zero(std::abs(z_disp[jb + p])) / plane_area;
    for (int ks = 0, ki = 0; ks < ShellCount; ++ks)
    {
      for (size_t p = 0; p < nb; ++p)
        shell_accum[p] = 0.0;
      for (; ki < shell_bounds[ks + 1]; ++ki)
      {
        phase_table_1d.evalPhasesBlock(k_idx[ki], nb, cr, ci);
#pragma omp simd
        for (size_t p = 0; p < nb; ++p)
          shell_accum[p] += cr[p];
      }
      const fullPrecisionReal fk = Shell_kernel[ks];
      const fullPrecisionReal km = shell_norms[ks];
      for (size_t p = 0; p < nb; ++p)
        vk[p] += shell_accum[p] * fk * slabKernel(std::abs(z_disp[jb + p]), km);
    }
    total = std::inner_product(pair_charges + jb, pair_charges + jb + nb, vk, total);
  }
  return total;
}

CoulombSplitQuasi2D::fullPrecisionReal CoulombSplitQuasi2D::slabLogTerm(fullPrecisionReal z, fullPrecisionReal k) const
{
  fullPrecisionReal z1 = alpha*z;
  fullPrecisionReal k1 = k/(2*alpha);
  fullPrecisionReal log_slab_factor = k*z + std::log(erfc(z1+k1));
  return log_slab_factor;
}

void CoulombSplitQuasi2D::fillKernel(const KSpaceGrid& KGrid)
{
  const fullPrecisionReal recip_norm = M_PI / plane_area;
  fullPrecisionReal k_norm, uk;
  const auto& kvec_cartesian = KGrid.getCartKPoints();
  Fk.resize(kvec_cartesian.size());
  ShellCount = KGrid.getShellOffsets().size() - 1;
  Shell_kernel.resize(ShellCount);

  shell_norms.resize(ShellCount);
  for (int ks = 0, ki = 0; ks < Shell_kernel.size(); ks++)
  {
    k_norm = std::sqrt(KGrid.getKMagSquared()[ki]);
    shell_norms[ks] = k_norm;
    uk = recip_norm/k_norm;
    Shell_kernel[ks] = uk;
    while (ki < KGrid.getShellOffsets()[ks + 1] && ki < Fk.size())
      Fk[ki++] = uk;
  }
}

CoulombSplitQuasi2D::fullPrecisionReal CoulombSplitQuasi2D::slabKernel(fullPrecisionReal z, fullPrecisionReal k) const
{
  fullPrecisionReal first_part, second_part;
  first_part = std::exp(slabLogTerm( z, k));
  second_part = std::exp(slabLogTerm(-z, k));
  return first_part+second_part;
}

CoulombSplitQuasi2D::fullPrecisionReal CoulombSplitQuasi2D::slab_short_zero(fullPrecisionReal z) const
{
  fullPrecisionReal z1 = alpha*z;
  fullPrecisionReal first_part = std::exp(-z1*z1) * 2*std::sqrt(M_PI)/alpha;
  fullPrecisionReal second_part = 2*M_PI*z*erfc(z1);
  return first_part-second_part;
}

}
