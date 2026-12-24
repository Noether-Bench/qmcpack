
#ifndef SIMLIB_BLENDREP_CENTER_ORBITALS_H
#define SIMLIB_BLENDREP_CENTER_ORBITALS_H

#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "MathKernels/Angular/SphHarmTensor.h"
#include "spline_kernels/SplineBlock1D.hpp"
#include "MathKernels/CutoffTaper.hpp"

class MpiContext;

namespace simlib
{
class h5io_store;

template<class ST>
class BlendRepSetLoader;

template<typename ST>
class CenterSplineBlock
{
public:
  static const int D = 3;
  using CenterSplineBoundary = typename spline_storage_traits<ST, 1>::BoundaryKind;
  using SpaceVec    = FixedVector<ST, D>;
  using value_type   = ST;

  using alignedVec_type = simd_vector<ST>;

private:
  ST sample_coord_min;
  ST rmin_floor;
  ST min_spacing, blend_inner_radius, spline_radius, exclusive_radius;
  int spline_npoints, PaddedNpoints;
  int BandCount, NbAligned;
  SpaceVec site_pos;
  const int max_l, lm_count;
  SphHarmTensor<ST> Ylm;
  alignedVec_type ang_momenta;
  alignedVec_type inv_r_powers;
  std::shared_ptr<SplineBlock1D<ST>> SplineStore;
  std::shared_ptr<std::vector<ST>> saved_coefs_;

  alignedVec_type radialVBuf, radialGBuf, radialLBuf;

public:
  CenterSplineBlock(int MaxAngular) : max_l(MaxAngular), lm_count((MaxAngular + 1) * (MaxAngular + 1)), Ylm(MaxAngular)
  {
    inv_r_powers.resize(lm_count);
    ang_momenta.resize(lm_count);
    for (int l = 0; l <= max_l; l++)
      for (int m = -l; m <= l; m++)
        ang_momenta[l * (l + 1) + m] = l;
    sample_coord_min      = std::exp(std::log(std::numeric_limits<ST>::min()) / std::max(MaxAngular, 1));
    sample_coord_min      = std::max(sample_coord_min, std::numeric_limits<ST>::epsilon());
    rmin_floor = std::max(sample_coord_min, std::sqrt(std::numeric_limits<ST>::epsilon()));
  }
  inline void reserveBandStorage(size_t Nb)
  {
    BandCount = Nb;
    NbAligned     = paddedElemCount<ST>(Nb);
    radialVBuf.resize(NbAligned * lm_count);
    radialGBuf.resize(NbAligned * lm_count);
    radialLBuf.resize(NbAligned * lm_count);
    create_spline();
  }
  ST getBlendInnerRadius() const { return blend_inner_radius; }
  ST getGridRadius() const { return spline_radius; }
  ST getExclusiveRadius() const { return exclusive_radius; }
  int getGridCount() const { return spline_npoints; }
  int getMaxAngMom() const { return max_l; }
  const SpaceVec& getSitePos() const { return site_pos; }
  ST limitRadius() const { return min_spacing; }

  void bcast_block_data(MpiContext& comm);
  void gather_block_data(MpiContext& comm, const std::vector<int>& offset);

  inline void create_spline()
  {
    CenterSplineBoundary bc;
    bc.left_kind = CLAMPED;
    bc.rBoundCode = ZERO_CURVATURE;
    UniformAxis bin_counts;
    bin_counts.start = 0.0;
    bin_counts.end   = spline_radius;
    bin_counts.num   = spline_npoints;
    SplineStore = std::make_shared<SplineBlock1D<ST>>();
    SplineStore->create(bin_counts, bc, lm_count * NbAligned);
  }

  template<typename PT, typename VT>
  inline void set_site_params(const PT& R,
                       const VT& outer_radius_in,
                       const VT& blend_inner_radius_in,
                       const VT& spline_radius_in,
                       const VT& exclusive_radius_in,
                       const int spline_npoints_in)
  {
    site_pos[0]          = R[0];
    site_pos[1]          = R[1];
    site_pos[2]          = R[2];
    min_spacing                 = outer_radius_in;
    blend_inner_radius          = blend_inner_radius_in;
    spline_radius          = spline_radius_in;
    spline_npoints         = spline_npoints_in;
    exclusive_radius = exclusive_radius_in;
    PaddedNpoints                  = spline_npoints + 2;
  }

  inline void set_spline(UniformSpline_1d_d* spline, int lm, int spline_slot)
  { SplineStore->copy_spline(spline, lm * NbAligned + spline_slot, 0, PaddedNpoints); }

  inline size_t getFootprintBytes() const { return SplineStore->footprintBytes(); }

  inline void zero_denormals() { SplineStore->zero_denormals(); }

  bool load_block_splines(h5io_store& h5f);
  bool save_block_splines(h5io_store& h5f);

  template<typename VV>
  inline void evaluate_value(const ST& r, const SpaceVec& dr, VV& myV)
  {
    if (r > std::numeric_limits<ST>::epsilon())
      Ylm.sumPairValues(dr[0] / r, dr[1] / r, dr[2] / r);
    else
      Ylm.sumPairValues(0, 0, 1);
    const ST* restrict harmonic_values = Ylm[0];

    constexpr ST cnil(0);
    ST* restrict val       = myV.data();
    ST* restrict radial_v_ptr = radialVBuf.data();
    std::fill(myV.begin(), myV.end(), cnil);

    SplineStore->tally_walker_energies(r, radialVBuf);

    for (size_t lm = 0; lm < lm_count; lm++)
    {
#pragma omp simd aligned(val, radial_v_ptr : MC_SIMD_ALIGNMENT)
      for (size_t ib = 0; ib < myV.size(); ib++)
        val[ib] += harmonic_values[lm] * radial_v_ptr[ib];
      radial_v_ptr += NbAligned;
    }
  }

  template<typename OFFSETS, typename VM>
  inline void fillBatchValues(const OFFSETS& PairOffsets, const int atom_index, const ST& r, VM& multi_center_values)
  {
    if (r <= std::numeric_limits<ST>::epsilon())
      Ylm.sumPairValues(0, 0, 1);
    const ST* restrict harmonic_values = Ylm[0];

    const size_t m = multi_center_values.cols();
    constexpr ST cnil(0);
    std::fill(multi_center_values.begin(), multi_center_values.end(), cnil);
    SplineStore->tally_walker_energies(r, radialVBuf);

    for (int ivp = 0; ivp < PairOffsets.size(); ivp++)
    {
      SpaceVec dr = PairOffsets[ivp][atom_index];
      if (r > std::numeric_limits<ST>::epsilon())
        Ylm.sumPairValues(-dr[0] / r, -dr[1] / r, -dr[2] / r);

      ST* restrict val       = multi_center_values[ivp];
      ST* restrict radial_v_ptr = radialVBuf.data();
      for (size_t lm = 0; lm < lm_count; lm++)
      {
#pragma omp simd aligned(val, radial_v_ptr : MC_SIMD_ALIGNMENT)
        for (size_t ib = 0; ib < m; ib++)
          val[ib] += harmonic_values[lm] * radial_v_ptr[ib];
        radial_v_ptr += NbAligned;
      }
    }
  }

  template<typename VV, typename GV>
  inline void evaluate_vdl(const ST& r, const SpaceVec& dr, VV& myV, GV& myG, VV& myL)
  {
    ST drx, dry, drz, dir_x, dir_y, dir_z, inv_radius;
    if (r > sample_coord_min)
    {
      inv_radius = 1.0 / r;
    }
    else
    {
      inv_radius = 0;
    }
    drx   = dr[0];
    dry   = dr[1];
    drz   = dr[2];
    dir_x = drx * inv_radius;
    dir_y = dry * inv_radius;
    dir_z = drz * inv_radius;

    Ylm.evaluateVdl(drx, dry, drz);
    const ST* restrict harmonic_values  = Ylm[0];
    const ST* restrict Harm_grad_x = Ylm[1];
    const ST* restrict Harm_grad_y = Ylm[2];
    const ST* restrict Harm_grad_z = Ylm[3];

    ST* restrict g0 = myG.data(0);
    ST* restrict g1 = myG.data(1);
    ST* restrict g2 = myG.data(2);
    constexpr ST cnil(0), cunit(1), half_const(0.5);
    std::fill(myV.begin(), myV.end(), cnil);
    std::fill(g0, g0 + NbAligned, cnil);
    std::fill(g1, g1 + NbAligned, cnil);
    std::fill(g2, g2 + NbAligned, cnil);
    std::fill(myL.begin(), myL.end(), cnil);
    ST* restrict val        = myV.data();
    ST* restrict laplacian_values       = myL.data();
    ST* restrict radial_v_ptr  = radialVBuf.data();
    ST* restrict radial_g_ptr = radialGBuf.data();
    ST* restrict radial_l_ptr = radialLBuf.data();

    SplineStore->evaluate_vdl(r, radialVBuf, radialGBuf, radialLBuf);

    if (r > rmin_floor)
    {
      inv_r_powers[0] = cunit;
      ST inv_r_running    = cunit;
      for (int l = 1; l <= max_l; l++)
      {
        inv_r_running *= inv_radius;
        for (int m = -l, lm = l * l; m <= l; m++, lm++)
          inv_r_powers[lm] = inv_r_running;
      }

      for (size_t lm = 0; lm < lm_count; lm++)
      {
        const ST& ang_l      = ang_momenta[lm];
        const ST& inv_r_pow    = inv_r_powers[lm];
        const ST Harm_scaled = harmonic_values[lm] * inv_r_pow;
        const ST dir_dot_harm  = (dir_x * Harm_grad_x[lm] + dir_y * Harm_grad_y[lm] + dir_z * Harm_grad_z[lm]) * inv_r_pow;
#pragma omp simd aligned(val, g0, g1, g2, laplacian_values, radial_v_ptr, radial_g_ptr, radial_l_ptr : MC_SIMD_ALIGNMENT)
        for (size_t ib = 0; ib < myV.size(); ib++)
        {
          const ST radial_v_val = radial_v_ptr[ib];
          const ST radial_g_val = radial_g_ptr[ib];
          const ST local_laplacian_val = radial_l_ptr[ib];
          const ST RadialCorrection = ang_l * inv_radius * radial_v_val;
          val[ib] += Harm_scaled * radial_v_val;

          const ST w_radial = radial_g_val * Harm_scaled;
          const ST w_angular = radial_v_val * inv_r_pow;
          const ST w_correction = -RadialCorrection * Harm_scaled;
          g0[ib] += w_radial * dir_x + w_angular * Harm_grad_x[lm] + w_correction * dir_x;
          g1[ib] += w_radial * dir_y + w_angular * Harm_grad_y[lm] + w_correction * dir_y;
          g2[ib] += w_radial * dir_z + w_angular * Harm_grad_z[lm] + w_correction * dir_z;

          laplacian_values[ib] += (local_laplacian_val + (radial_g_val * (2 - ang_l) - RadialCorrection) * inv_radius) * Harm_scaled + (radial_g_val - RadialCorrection) * dir_dot_harm;
        }
        radial_v_ptr += NbAligned;
        radial_g_ptr += NbAligned;
        radial_l_ptr += NbAligned;
      }
    }
    else if (r > sample_coord_min)
    {
      std::cout << "Warning: an electron is very close to an ion, distance=" << r << " be careful!" << std::endl;
      inv_r_powers[0] = cunit;
      ST inv_r_running    = cunit;
      for (int l = 1; l <= max_l; l++)
      {
        inv_r_running *= inv_radius;
        for (int m = -l, lm = l * l; m <= l; m++, lm++)
          inv_r_powers[lm] = inv_r_running;
      }

      for (size_t lm = 0; lm < lm_count; lm++)
      {
        const ST& ang_l      = ang_momenta[lm];
        const ST& inv_r_pow    = inv_r_powers[lm];
        const ST Harm_scaled = harmonic_values[lm] * inv_r_pow;
        const ST dir_dot_harm  = (Harm_grad_x[lm] * dir_x + Harm_grad_y[lm] * dir_y + Harm_grad_z[lm] * dir_z) * inv_r_pow * r;
#pragma omp simd aligned(val, g0, g1, g2, laplacian_values, radial_v_ptr, radial_g_ptr, radial_l_ptr : MC_SIMD_ALIGNMENT)
        for (size_t ib = 0; ib < myV.size(); ib++)
        {
          const ST radial_v_val = radial_v_ptr[ib];
          const ST radial_g_val = radial_g_ptr[ib];
          const ST local_laplacian_val = radial_l_ptr[ib];
          const ST RadialCorrection = Harm_scaled * radial_v_val;
          val[ib] += RadialCorrection;

          const ST w_radial = radial_g_val * Harm_scaled;
          const ST w_angular = radial_v_val * inv_r_pow;
          const ST w_correction = -ang_l * RadialCorrection * inv_radius;
          g0[ib] += w_radial * dir_x + w_angular * Harm_grad_x[lm] + w_correction * dir_x;
          g1[ib] += w_radial * dir_y + w_angular * Harm_grad_y[lm] + w_correction * dir_y;
          g2[ib] += w_radial * dir_z + w_angular * Harm_grad_z[lm] + w_correction * dir_z;

          laplacian_values[ib] += local_laplacian_val * (cunit - half_const * ang_l) * (3 * Harm_scaled + dir_dot_harm);
        }
        radial_v_ptr += NbAligned;
        radial_g_ptr += NbAligned;
        radial_l_ptr += NbAligned;
      }
    }
    else
    {
      std::cout << "Warning: an electron is on top of an ion!" << std::endl;

#pragma omp simd aligned(val, laplacian_values, radial_v_ptr, radial_l_ptr : MC_SIMD_ALIGNMENT)
      for (size_t ib = 0; ib < myV.size(); ib++)
      {
        val[ib] = harmonic_values[0] * radial_v_ptr[ib];

        laplacian_values[ib] = radial_l_ptr[ib] * static_cast<ST>(3) * harmonic_values[0];
      }
      radial_v_ptr += NbAligned;
      radial_g_ptr += NbAligned;
      radial_l_ptr += NbAligned;
      if (lm_count > 0)
      {
        for (size_t lm = 1; lm < 4; lm++)
        {
#pragma omp simd aligned(g0, g1, g2, radial_g_ptr : MC_SIMD_ALIGNMENT)
          for (size_t ib = 0; ib < myV.size(); ib++)
          {
            const ST radial_g_val = radial_g_ptr[ib];
            g0[ib] += radial_g_val * Harm_grad_x[lm];
            g1[ib] += radial_g_val * Harm_grad_y[lm];
            g2[ib] += radial_g_val * Harm_grad_z[lm];
          }
          radial_g_ptr += NbAligned;
        }
      }
    }
  }

  template<typename VV, typename GV, typename HT>
  void evaluate_vdh(const ST& r, const SpaceVec& dr, VV& myV, GV& myG, HT& myH)
  {
    RUN_ABORT("CenterSplineBlock::evaluate_vdh");
  }

  void snapshotParamsForRotation()
  {
    const auto spline_ptr     = SplineStore->getSplineHandle();
    const auto coef_storage_len = spline_ptr->coef_count;
    saved_coefs_                = std::make_shared<std::vector<ST>>(coef_storage_len);
    std::copy_n(spline_ptr->param_vec, coef_storage_len, saved_coefs_->begin());
  }

  template<typename VM>
  void rotateOrbitals(const VM& rot_unitary, bool reuse_saved_copy)
  {
    const auto spline_ptr = SplineStore->getSplineHandle();
    assert(spline_ptr != nullptr);
    const auto coef_ptr      = spline_ptr->param_vec;
    const auto SplineCount       = spline_ptr->aligned_spline_count;
    const auto coef_storage_len = spline_ptr->coef_count;
    const auto AoBasisSize   = coef_storage_len / SplineCount;
    const auto RotOrbitalCount      = rot_unitary.first_dim_size();

    if (!reuse_saved_copy)
    {
      assert(saved_coefs_ != nullptr);
      std::copy_n(coef_ptr, coef_storage_len, saved_coefs_->begin());
    }

#ifdef MC_COMPLEX
    for (size_t lm_index = 0; lm_index < lm_count; lm_index++)
      for (size_t i = 0; i < AoBasisSize; i++)
        for (size_t j = 0; j < RotOrbitalCount; j++)
        {
          const auto elem_offset = i * SplineCount + lm_index * NbAligned + 2 * j;
          ST rot_accum_re{0.};
          ST rot_accum_im{0.};
          for (size_t k = 0; k < RotOrbitalCount; k++)
          {
            const auto index = i * SplineCount + lm_index * NbAligned + 2 * k;
            ST zr            = (*saved_coefs_)[index];
            ST zi            = (*saved_coefs_)[index + 1];
            ST wr            = rot_unitary[k][j].real();
            ST wi            = rot_unitary[k][j].imag();
            rot_accum_re += zr * wr - zi * wi;
            rot_accum_im += zr * wi + zi * wr;
          }
          coef_ptr[elem_offset]     = rot_accum_re;
          coef_ptr[elem_offset + 1] = rot_accum_im;
        }
#else
    for (size_t lm_index = 0; lm_index < lm_count; lm_index++)
      for (size_t i = 0; i < AoBasisSize; i++)
        for (size_t j = 0; j < RotOrbitalCount; j++)
        {
          const auto elem_offset = i * SplineCount + lm_index * NbAligned + j;
          ST rot_accum{0.};
          for (size_t k = 0; k < RotOrbitalCount; k++)
          {
            const auto index = i * SplineCount + lm_index * NbAligned + k;
            rot_accum += (*saved_coefs_)[index] * rot_unitary[k][j];
          }
          coef_ptr[elem_offset] = rot_accum;
        }
#endif
  }
};

template<typename ST>
class AtomCenteredSplines
{
public:
  static const int D = 3;
  using SpaceVec    = typename CenterSplineBlock<ST>::SpaceVec;
  using WorkFloatType     = typename SeparationTable::WorkFloatType;
  using PointVec      = typename SeparationTable::PointVec;

  enum class SpatialZone
  {
    INTERIOR,
    BLENDED,
    EXTERIOR
  };

  struct LocationBlendInfo
  {
    WorkFloatType site_dist;
    PointVec offset_vec;
    SpaceVec image_pos;
    SpatialZone hybrid_zone;
    WorkFloatType f;
    WorkFloatType radial_deriv;
    WorkFloatType blend_d2;
  };

private:
  std::vector<CenterSplineBlock<ST>> CenterBlocks;
  int distTableID;
  std::vector<int> Tiled2Unit;
  enum class blend_schemes
  {
    BLEND_MATCHED = 0,
    BLEND_ALL,
    BLEND_PARTIAL
  } blend_scheme;
  taper_shapes blend_func_id;

  inline void selectZoneAndComputeBlend(const ST& blend_inner_radius,
                                              const ST& min_spacing,
                                              LocationBlendInfo& info) const
  {
    const WorkFloatType r = info.site_dist;
    if (r < blend_inner_radius)
      info.hybrid_zone = SpatialZone::INTERIOR;
    else if (r < min_spacing)
    {
      constexpr WorkFloatType cunit(1);
      const WorkFloatType scale = cunit / (min_spacing - blend_inner_radius);
      const WorkFloatType x     = (r - blend_inner_radius) * scale;
      info.f               = eval_taper(blend_func_id, x, info.radial_deriv, info.blend_d2);
      info.radial_deriv *= scale;
      info.blend_d2 *= scale * scale;
      info.hybrid_zone = SpatialZone::BLENDED;
    }
    else
      info.hybrid_zone = SpatialZone::EXTERIOR;
  }

public:
  AtomCenteredSplines() {}

  void snapshotParamsForRotation()
  {
    for (auto& site_orbitals : CenterBlocks)
      site_orbitals.snapshotParamsForRotation();
  }

  void set_site_params(const ParticleSystem& ion_pset_ptr, ParticleSystem& els, const std::vector<int>& order_map)
  {
    distTableID  = els.attachDistTable(ion_pset_ptr, DistTableMode::VP_FULL_TABLE_HOST);
    Tiled2Unit = order_map;
  }

  inline void reserveBandStorage(size_t Nb)
  {
    size_t TotalCoefBytes = 0;

    for (int ic = 0; ic < CenterBlocks.size(); ic++)
    {
      CenterBlocks[ic].reserveBandStorage(Nb);
      TotalCoefBytes += CenterBlocks[ic].getFootprintBytes();
    }

    run_log() << "MEMORY " << TotalCoefBytes / (1 << 20) << " MB allocated "
              << "for the atomic radial splines in hybrid orbital representation" << std::endl;
  }

  template<typename VM>
  void rotateOrbitals(const VM& rot_unitary, bool reuse_saved_copy)
  {
    for (auto& site_orbitals : CenterBlocks)
      site_orbitals.rotateOrbitals(rot_unitary, reuse_saved_copy);
  }

  void bcast_center_tables(MpiContext& comm);
  void gather_center_tables(MpiContext& comm, const std::vector<int>& offset);

  inline void zero_denormals()
  {
    for (int ic = 0; ic < CenterBlocks.size(); ic++)
      CenterBlocks[ic].zero_denormals();
  }

  bool load_center_splines(h5io_store& h5f);
  bool save_center_splines(h5io_store& h5f);

  template<typename VV>
  inline void evaluate_value(const ParticleSystem& P, const int iat, VV& myV, LocationBlendInfo& info)
  {
    const auto& dist_table  = P.getCrossDistTable(distTableID);
    const int atom_index = dist_table.find_closest_source(iat, info.site_dist, info.offset_vec, P.getActiveParticle() == iat);
    auto& mySite       = CenterBlocks[Tiled2Unit[atom_index]];
    selectZoneAndComputeBlend(mySite.getBlendInnerRadius(), mySite.limitRadius(), info);
    if (info.hybrid_zone != SpatialZone::EXTERIOR)
    {
      SpaceVec dr(-info.offset_vec[0], -info.offset_vec[1], -info.offset_vec[2]);
      info.image_pos = mySite.getSitePos() + dr;
      mySite.evaluate_value(info.site_dist, dr, myV);
    }
  }

  template<typename VM>
  inline void fillBatchValuesC2X(const ProbeParticleSet& VP, VM& multi_center_values, LocationBlendInfo& info)
  {
    const int atom_index = VP.refSourceParticleIndex;
    info.site_dist          = VP.getBasePS().getCrossDistTable(distTableID).distanceRowAt(VP.refParticleIndex)[atom_index];
    auto& mySite       = CenterBlocks[Tiled2Unit[atom_index]];
    selectZoneAndComputeBlend(mySite.getBlendInnerRadius(), mySite.limitRadius(), info);
    if (info.hybrid_zone != SpatialZone::EXTERIOR)
      mySite.fillBatchValues(VP.getCrossDistTable(distTableID).getShifts(), atom_index, info.site_dist, multi_center_values);
  }

  template<typename VM, typename PeriodicBox, typename SV>
  inline void fillBatchValuesR2R(const ProbeParticleSet& VP,
                                const PeriodicBox& cell_lattice_,
                                FixedVector<int, D>& GridShift,
                                VM& multi_center_values,
                                SV& image_signs,
                                LocationBlendInfo& info)
  {
    const int atom_index = VP.refSourceParticleIndex;
    info.site_dist          = VP.getBasePS().getCrossDistTable(distTableID).distanceRowAt(VP.refParticleIndex)[atom_index];
    auto& mySite       = CenterBlocks[Tiled2Unit[atom_index]];
    selectZoneAndComputeBlend(mySite.getBlendInnerRadius(), mySite.limitRadius(), info);
    if (info.hybrid_zone != SpatialZone::EXTERIOR)
    {
      const auto& pair_displacements = VP.getCrossDistTable(distTableID).getShifts();
      for (int ivp = 0; ivp < VP.particleCount(); ivp++)
        image_signs[ivp] = get_image_sign(VP.R[ivp], mySite.getSitePos() - pair_displacements[ivp][atom_index], cell_lattice_, GridShift);
      mySite.fillBatchValues(pair_displacements, atom_index, info.site_dist, multi_center_values);
    }
  }

  template<typename VV, typename GV>
  inline void evaluate_vdl(const ParticleSystem& P, const int iat, VV& myV, GV& myG, VV& myL, LocationBlendInfo& info)
  {
    const auto& dist_table  = P.getCrossDistTable(distTableID);
    const int atom_index = dist_table.find_closest_source(iat, info.site_dist, info.offset_vec, P.getActiveParticle() == iat);
    auto& mySite       = CenterBlocks[Tiled2Unit[atom_index]];
    selectZoneAndComputeBlend(mySite.getBlendInnerRadius(), mySite.limitRadius(), info);
    if (info.hybrid_zone != SpatialZone::EXTERIOR)
    {
      const SpaceVec dr(-info.offset_vec[0], -info.offset_vec[1], -info.offset_vec[2]);
      info.image_pos = mySite.getSitePos() + dr;
      mySite.evaluate_vdl(info.site_dist, dr, myV, myG, myL);
    }
  }

  template<typename VV, typename GV, typename HT>
  inline void evaluate_vdh(const ParticleSystem& P, const int iat, VV& myV, GV& myG, HT& myH, LocationBlendInfo& info)
  {
    const auto& dist_table  = P.getCrossDistTable(distTableID);
    const int atom_index = dist_table.find_closest_source(iat, info.site_dist, info.offset_vec, P.getActiveParticle() == iat);
    auto& mySite       = CenterBlocks[Tiled2Unit[atom_index]];
    selectZoneAndComputeBlend(mySite.getBlendInnerRadius(), mySite.limitRadius(), info);
    if (info.hybrid_zone != SpatialZone::EXTERIOR)
    {
      const SpaceVec dr(-info.offset_vec[0], -info.offset_vec[1], -info.offset_vec[2]);
      info.image_pos = mySite.getSitePos() + dr;
      mySite.evaluate_vdh(info.site_dist, dr, myV, myG, myH);
    }
  }

  template<typename PeriodicBox>
  inline int get_image_sign(const SpaceVec& r,
                         const SpaceVec& image_pos,
                         const PeriodicBox& cell_lattice_,
                         FixedVector<int, D>& GridShift) const
  {
    int image_sign          = 0;
    SpaceVec unit_shift = cell_lattice_.toLattice(r - image_pos);
    for (int i = 0; i < D; i++)
    {
      ST img = round(unit_shift[i]);
      image_sign += GridShift[i] * (int)img;
    }
    return image_sign;
  }

  bool is_VP_batchable(const ProbeParticleSet& VP) const
  {
    const int atom_index = VP.refSourceParticleIndex;
    auto& mySite       = CenterBlocks[Tiled2Unit[atom_index]];
    return VP.getBasePS().getCrossDistTable(distTableID).distanceRowAt(VP.refParticleIndex)[atom_index] <
        mySite.getExclusiveRadius();
  }

  template<typename VV>
  inline void blend_v(VV& psi, const VV& psi_atom, const WorkFloatType f) const
  {
    constexpr WorkFloatType cunit(1);
    for (size_t i = 0; i < psi.size(); i++)
      psi[i] = psi_atom[i] * f + psi[i] * (cunit - f);
  }

  template<typename VV, typename GV>
  inline void blend_vdl(VV& psi,
                                     GV& grad_psi,
                                     VV& laplacian_psi,
                                     const VV& psi_atom,
                                     const GV& dpsi_atom,
                                     const VV& d2psi_atom,
                                     const LocationBlendInfo& info) const
  {
    constexpr WorkFloatType cunit(1), const_two(2);
    const WorkFloatType inv_radius(1.0 / info.site_dist);
    auto& offset_vec = info.offset_vec;
    auto& f       = info.f;
    auto& radial_deriv   = info.radial_deriv;
    auto& blend_d2 = info.blend_d2;
    if (blend_scheme == blend_schemes::BLEND_MATCHED)
      for (size_t i = 0; i < psi.size(); i++)
      {
        laplacian_psi[i] = d2psi_atom[i] * f + laplacian_psi[i] * (cunit - f) + radial_deriv * inv_radius * const_two * dot(grad_psi[i] - dpsi_atom[i], offset_vec) +
            (psi_atom[i] - psi[i]) * (blend_d2 + const_two * inv_radius * radial_deriv);
        grad_psi[i] = dpsi_atom[i] * f + grad_psi[i] * (cunit - f) + radial_deriv * inv_radius * offset_vec * (psi[i] - psi_atom[i]);
        psi[i]  = psi_atom[i] * f + psi[i] * (cunit - f);
      }
    else if (blend_scheme == blend_schemes::BLEND_ALL)
      for (size_t i = 0; i < psi.size(); i++)
      {
        laplacian_psi[i] = d2psi_atom[i] * f + laplacian_psi[i] * (cunit - f);
        grad_psi[i]  = dpsi_atom[i] * f + grad_psi[i] * (cunit - f);
        psi[i]   = psi_atom[i] * f + psi[i] * (cunit - f);
      }
    else if (blend_scheme == blend_schemes::BLEND_PARTIAL)
      for (size_t i = 0; i < psi.size(); i++)
      {
        laplacian_psi[i] = d2psi_atom[i] * f + laplacian_psi[i] * (cunit - f) + radial_deriv * inv_radius * const_two * dot(grad_psi[i] - dpsi_atom[i], offset_vec);
        grad_psi[i]  = dpsi_atom[i] * f + grad_psi[i] * (cunit - f);
        psi[i]   = psi_atom[i] * f + psi[i] * (cunit - f);
      }
    else
      throw std::runtime_error("Unknown smooth scheme!");
  }

  friend class simlib::BlendRepSetLoader<ST>;
};

extern template class CenterSplineBlock<float>;
extern template class CenterSplineBlock<double>;
extern template class AtomCenteredSplines<float>;
extern template class AtomCenteredSplines<double>;
}
#endif
