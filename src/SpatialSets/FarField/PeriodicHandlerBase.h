

#ifndef SIMLIB_PERIODICHANDLERBASE_AND_DUMMY_H
#define SIMLIB_PERIODICHANDLERBASE_AND_DUMMY_H

#include "precision_types.h"
#include "FarField/ModePhaseTable.h"
#include "FarField/FourierDensity.h"
#include "SpatialSets/ParticleSystem.h"
#include <algorithm>

namespace simlib
{
struct PeriodicHandlerBase
{
  DECLARE_PRECISION_TYPES

  int ShellCount;
  fullPrecisionReal LR_recip_cutoff;
  fullPrecisionReal real_radius;
  Vector<fullPrecisionReal> Fk;
  Vector<fullPrecisionReal> Fkg;
  std::vector<SymmetricTensor<fullPrecisionReal, CORE_DIM>> fk_strain_tensor;
  Vector<fullPrecisionReal> FkStrainGrad;
  Vector<fullPrecisionReal> Shell_kernel;

  std::vector<fullPrecisionReal> param_vec;
  std::vector<fullPrecisionReal> grad_coefs;
  std::vector<fullPrecisionReal> strain_coefs;

  virtual fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const = 0;


  explicit PeriodicHandlerBase(fullPrecisionReal kc) : ShellCount(0), LR_recip_cutoff(kc), real_radius(0), HandlerName("PeriodicHandlerBase") {}

  virtual ~PeriodicHandlerBase() = default;

  inline fullPrecisionReal get_cutoff() const { return real_radius; }
  inline fullPrecisionReal get_k_cutoff() const { return LR_recip_cutoff; }

  inline fullPrecisionReal evaluate_shell_sum(const std::vector<int>& shell_bounds, const coordRealType* restrict sk) const
  {
    fullPrecisionReal vk = 0.0;
    for (int ks = 0, ki = 0; ks < ShellCount; ks++)
    {
      fullPrecisionReal u = 0;
      for (; ki < shell_bounds[ks + 1]; ki++)
        u += (*sk++);
      vk += Shell_kernel[ks] * u;
    }
    return vk;
  }

  inline fullPrecisionReal tally_walker_energies(const std::vector<int>& shell_bounds,
                            const coordRealType* restrict rho1_re,
                            const coordRealType* restrict rho1_im,
                            const coordRealType* restrict rho2_re,
                            const coordRealType* restrict rho2_im) const
  {
    fullPrecisionReal vk = 0.0;
    for (int ks = 0, ki = 0; ks < ShellCount; ks++)
    {
      fullPrecisionReal u = 0;
      for (; ki < shell_bounds[ks + 1]; ki++)
        u += ((*rho1_re++) * (*rho2_re++) + (*rho1_im++) * (*rho2_im++));
      vk += Shell_kernel[ks] * u;
    }
    return vk;
  }

  virtual fullPrecisionReal evaluate_slab_origin(const std::vector<int>& shell_bounds) const { return 0.0; }

  virtual fullPrecisionReal evaluate_slab_potential(const PeriodicCell& box_lattice,
                                  const KSpaceGrid& kpoint_table,
                                  const SoaStorage<coordRealType, CORE_DIM>& dr,
                                  size_t pair_displacement_total,
                                  const coordRealType* restrict pair_charges,
                                  ModePhaseTable<CORE_DIM, 64, coordRealType>& phase_table_1d) const
  {
    return 0.0;
  }

  template<typename OutScalar>
  inline fullPrecisionReal evaluateParticleEnergies(const ParticleSystem& A,
                                       const ParticleSystem& B,
                                       const std::vector<coordRealType>& setACharges,
                                       const std::vector<coordRealType>& setBSpeciesCharges,
                                       OutScalar* potential_out) const
  {
    const auto& kpoint_table         = B.getSystemCell().getKVectors();
    const auto& shell_bounds         = kpoint_table.getShellOffsets();
    const auto& k_idx           = kpoint_table.getKIdxList();
    const FourierDensity& skB      = B.getStructFactor();
    const size_t nk            = shell_bounds[ShellCount];
    const size_t species_count_b = setBSpeciesCharges.size();

    std::vector<fullPrecisionReal> weighted_rho_re(nk, 0.0);
    std::vector<fullPrecisionReal> weighted_rho_im(nk, 0.0);
    for (size_t s = 0; s < species_count_b; ++s)
    {
      const fullPrecisionReal qs        = setBSpeciesCharges[s];
      const coordRealType* species_rho_re = skB.density_real[s];
      const coordRealType* species_rho_im = skB.sk_density_imag[s];
      for (int ks = 0, ki = 0; ks < ShellCount; ++ks)
      {
        const fullPrecisionReal w = qs * Shell_kernel[ks];
        for (; ki < shell_bounds[ks + 1]; ++ki)
        {
          weighted_rho_re[ki] += w * species_rho_re[ki];
          weighted_rho_im[ki] += w * species_rho_im[ki];
        }
      }
    }

    const auto& box_lattice           = A.getLongRangeBox();
    const auto& soa_positions         = A.getPosStore().getAllPositions();
    const size_t particle_count_a    = setACharges.size();
    constexpr size_t block_size = 64;
    ModePhaseTable<CORE_DIM, block_size, coordRealType> phase_table_1d(kpoint_table.getIndexMax(), kpoint_table.getTwistVector());
    alignas(MC_SIMD_ALIGNMENT) coordRealType cr[block_size];
    alignas(MC_SIMD_ALIGNMENT) coordRealType ci[block_size];
    alignas(MC_SIMD_ALIGNMENT) fullPrecisionReal potential_block[block_size];
    fullPrecisionReal potential_total = 0.0;

    for (size_t ip = 0; ip < particle_count_a; ip += block_size)
    {
      const size_t nb = std::min(block_size, particle_count_a - ip);
      phase_table_1d.accel_ops(box_lattice, soa_positions, ip, nb);
      std::fill(potential_block, potential_block + nb, fullPrecisionReal(0));
      for (size_t ki = 0; ki < nk; ++ki)
      {
        phase_table_1d.evalPhasesBlock(k_idx[ki], nb, cr, ci);
        const fullPrecisionReal wr = weighted_rho_re[ki];
        const fullPrecisionReal wi = weighted_rho_im[ki];
#pragma omp simd
        for (size_t p = 0; p < nb; ++p)
          potential_block[p] += wr * cr[p] + wi * ci[p];
      }
      for (size_t p = 0; p < nb; ++p)
      {
        const fullPrecisionReal v1 = 0.5 * setACharges[ip + p] * potential_block[p];
        potential_out[ip + p] += v1;
        potential_total += v1;
      }
    }
    return potential_total;
  }

  inline void valueAndGradient(const ParticleSystem& A,
                           const ParticleSystem& B,
                           int species_b,
                           std::vector<coordRealType>& Zat,
                           std::vector<FixedVector<coordRealType, CORE_DIM>>& particle_grads) const
  {
    const auto& kpoint_table                    = A.getSystemCell().getKVectors();
    const auto& k_idx                      = kpoint_table.getKIdxList();
    const std::vector<PointVec>& kvec_cartesian = kpoint_table.getCartKPoints();
    const coordRealType* rho_b_re              = B.getStructFactor().density_real[species_b];
    const coordRealType* rho_b_im              = B.getStructFactor().sk_density_imag[species_b];
    const size_t nk                       = Fk.size();
    const auto& box_lattice                     = A.getLongRangeBox();
    const auto& soa_positions                   = A.getPosStore().getAllPositions();
    const size_t particle_count_a              = Zat.size();
    constexpr size_t block_size           = 64;
    ModePhaseTable<CORE_DIM, block_size, coordRealType> phase_table_1d(kpoint_table.getIndexMax(), kpoint_table.getTwistVector());
    alignas(MC_SIMD_ALIGNMENT) coordRealType cr[block_size];
    alignas(MC_SIMD_ALIGNMENT) coordRealType ci[block_size];
    alignas(MC_SIMD_ALIGNMENT) fullPrecisionReal grad_block[CORE_DIM][block_size];

    for (size_t ip = 0; ip < particle_count_a; ip += block_size)
    {
      const size_t nb = std::min(block_size, particle_count_a - ip);
      phase_table_1d.accel_ops(box_lattice, soa_positions, ip, nb);
      for (int d = 0; d < CORE_DIM; ++d)
        for (size_t p = 0; p < nb; ++p)
          grad_block[d][p] = 0.0;
      for (size_t ki = 0; ki < nk; ++ki)
      {
        phase_table_1d.evalPhasesBlock(k_idx[ki], nb, cr, ci);
        const fullPrecisionReal fr = Fkg[ki] * rho_b_re[ki];
        const fullPrecisionReal fi = Fkg[ki] * rho_b_im[ki];
        for (int d = 0; d < CORE_DIM; ++d)
        {
          const fullPrecisionReal kd = kvec_cartesian[ki][d];
#pragma omp simd
          for (size_t p = 0; p < nb; ++p)
            grad_block[d][p] += kd * (cr[p] * fi - ci[p] * fr);
        }
      }
      for (size_t p = 0; p < nb; ++p)
        for (int d = 0; d < CORE_DIM; ++d)
          particle_grads[ip + p][d] -= Zat[ip + p] * grad_block[d][p];
    }
  }

  inline SymmetricTensor<coordRealType, CORE_DIM> evaluateVirialTensor(const std::vector<int>& shell_bounds,
                                                        const coordRealType* rho_a_re,
                                                        const coordRealType* rho_a_im,
                                                        const coordRealType* rho_b_re,
                                                        const coordRealType* rho_b_im) const
  {
    SymmetricTensor<coordRealType, CORE_DIM> accum_stress;
    for (int ki = 0; ki < fk_strain_tensor.size(); ki++)
    {
      accum_stress += (rho_a_re[ki] * rho_b_re[ki] + rho_a_im[ki] * rho_b_im[ki]) * fk_strain_tensor[ki];
    }

    return accum_stress;
  }

  virtual fullPrecisionReal evaluateShortRangeKzero() const { return 0.0; }
  virtual fullPrecisionReal evaluateLongRange_r0() const { return 0.0; }

  virtual SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateLongRangeOriginStrainDeriv() const { return 0; };
  virtual SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateShortRangeKzeroStrainDeriv() const { return 0; };
  virtual SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateLongRangeStrainDeriv(FixedVector<coordRealType, CORE_DIM> k, coordRealType k_norm) const
  {
    return 0;
  };
  virtual SymmetricTensor<fullPrecisionReal, CORE_DIM> evaluateShortRangeStrainDeriv(FixedVector<coordRealType, CORE_DIM> r, coordRealType separation_norm) const
  {
    return 0;
  };

  virtual void initSplit(ParticleSystem& ref)              = 0;
  virtual void BuildPartition(ParticleSystem& ref, fullPrecisionReal ws_rad_in) = 0;

  virtual fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const = 0;
  virtual fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const               = 0;
  virtual fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const     = 0;

  virtual fullPrecisionReal longDeriv(fullPrecisionReal r) const
  {
    RUN_ABORT("Error: longDeriv(r) is not implemented in " + HandlerName + "\n");
    return 0.0;
  };

  virtual PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const = 0;

protected:
  std::string HandlerName;
};

template<class KernelType>
struct DummyPeriodicHandler : public PeriodicHandlerBase
{
  KernelType pairEvalFn;

  DummyPeriodicHandler(fullPrecisionReal kc = -1.0) : PeriodicHandlerBase(kc) {}

  DummyPeriodicHandler(const DummyPeriodicHandler& aLR) : PeriodicHandlerBase(aLR) {}

  void initSplit(ParticleSystem& ref) override
  {
    fullPrecisionReal norm = 4.0 * M_PI / ref.cellLattice().CellMeasure;
    fullPrecisionReal k_cutoff_sq = LR_recip_cutoff * LR_recip_cutoff;
    auto& KGrid(ref.getSystemCell().getKVectors());
    int shell_last_index = KGrid.getShellOffsets().size() - 1;
    const auto& kk(KGrid.getKMagSquared());
    int ksh = 0, ik = 0;
    while (ksh < shell_last_index)
    {
      if (kk[ik] > k_cutoff_sq)
        break;
      ik = KGrid.getShellOffsets()[++ksh];
    }
    ShellCount = ksh;
    Shell_kernel.resize(ShellCount);
    Fk.resize(KGrid.getCartKPoints().size());
    for (ksh = 0, ik = 0; ksh < ShellCount; ksh++, ik++)
    {
      fullPrecisionReal v  = norm * pairEvalFn(kk[KGrid.getShellOffsets()[ksh]]);
      Shell_kernel[ksh] = v;
      for (; ik < KGrid.getShellOffsets()[ksh + 1]; ik++)
        Fk[ik] = v;
    }
  }

  fullPrecisionReal evaluate_kspace_potential(fullPrecisionReal k) const override { return 0.0; }
  fullPrecisionReal tally_walker_energies(fullPrecisionReal r, fullPrecisionReal inv_radius) const override { return 0.0; }
  fullPrecisionReal evaluateLongRange(fullPrecisionReal r) const override { return 0.0; }
  fullPrecisionReal shortDeriv(fullPrecisionReal r, fullPrecisionReal inv_radius) const override { return 0.0; }
  void BuildPartition(ParticleSystem& ref, fullPrecisionReal ws_rad_in) override {}
  PeriodicHandlerBase* makeReplica(ParticleSystem& ref) const override { return new DummyPeriodicHandler<KernelType>(LR_recip_cutoff); }
};

}
#endif
