

#include "FourierDensity.h"
#include "ParticleSystem.h"
#include "PeriodicCoulombSingleton.h"

namespace simlib
{
FourierDensity::FourierDensity(const KSpaceGrid& kvector_set)
    : periodicity_kind(SUPERCELL_PERIODIC),
      kvec_store_(kvector_set),
      mode_phase_(kvec_store_.getIndexMax(), kvec_store_.getTwistVector()),
      refresh_timer_(allocGlobalTimer("FourierDensity::update_all_part", timer_level_detailed))
{
  if (PeriodicCoulombSingleton::isSlabMode())
  {
    run_log() << "  Setting FourierDensity::periodicity_kind=CELL_SLAB " << std::endl;
    periodicity_kind = CELL_SLAB;
  }
}

FourierDensity::~FourierDensity() = default;

void FourierDensity::refreshAllFactors(const ParticleSystem& P)
{
  ScopedWallTimer relative_expr(refresh_timer_);
  computeFourierDensity(P);
}

void FourierDensity::batch_refreshAllFactors(const RefListWithHead<FourierDensity>& struct_factor_list,
                                  const RefListWithHead<ParticleSystem>& particle_sets)
{
  ScopedWallTimer relative_expr(struct_factor_list.getHead().refresh_timer_);
  for (int iw = 0; iw < struct_factor_list.size(); ++iw)
    struct_factor_list[iw].computeFourierDensity(particle_sets[iw]);
}


void FourierDensity::computeFourierDensity(const ParticleSystem& P)
{
  const size_t species_tally = P.species_total();
  const size_t nk          = kvec_store_.getKPointCount();
  density_real.resize(species_tally, nk);
  sk_density_imag.resize(species_tally, nk);
  density_real = 0.0;
  sk_density_imag = 0.0;
  const auto& k_idx          = kvec_store_.getKIdxList();
  const auto& box_lattice         = P.getLongRangeBox();
  const auto& soa_positions       = P.getPosStore().getAllPositions();
  const auto& species_boundaries = P.get_group_bounds();
  constexpr size_t block_size = decltype(mode_phase_)::getBatchLimit();
  for (size_t is = 0; is < species_tally; ++is)
  {
    auto* restrict density_real_ptr = density_real[is];
    auto* restrict density_imag_ptr = sk_density_imag[is];
    const size_t particle_begin     = species_boundaries[is];
    const size_t particle_end       = species_boundaries[is + 1];
    for (size_t ip = particle_begin; ip < particle_end; ip += block_size)
    {
      const size_t nb = std::min(block_size, particle_end - ip);
      mode_phase_.accel_ops(box_lattice, soa_positions, ip, nb);
      for (size_t ki = 0; ki < nk; ++ki)
      {
        WorkFloatType sr, si;
        mode_phase_.sumPhases(k_idx[ki], nb, sr, si);
        density_real_ptr[ki] += sr;
        density_imag_ptr[ki] += si;
      }
    }
  }
}

}
