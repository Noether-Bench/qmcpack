
#ifndef SIMLIB_MODE_PHASE_TABLE_H
#define SIMLIB_MODE_PHASE_TABLE_H

#include <algorithm>
#include <array>
#include <cassert>
#include "ConfigDefs.h"
#include "CPU/unit_phase.h"
#include "CoreSoA/SoaStorage.h"
#include "SpatialSets/PeriodicCell/BravaisCell.h"

namespace simlib
{
template<typename T, unsigned DIM, typename Vec>
std::array<T, DIM> toFixedArray(const Vec& v)
{
  std::array<T, DIM> arr{};
  for (unsigned d = 0; d < DIM; ++d)
    arr[d] = static_cast<T>(v[d]);
  return arr;
}

template<unsigned DIM, size_t BATCH_LIMIT = 64, typename ELEM_TYPE = MCTraits::WorkFloatType>
class ModePhaseTable
{
  static_assert(BATCH_LIMIT > 0 && (BATCH_LIMIT * sizeof(ELEM_TYPE)) % MC_SIMD_ALIGNMENT == 0,
                "BATCH_LIMIT must be a positive multiple of MC_SIMD_ALIGNMENT / sizeof(ELEM_TYPE)");

  using HighPrecNumber = MCTraits::FullReal;

public:
  template<typename IndexVec, typename TwistAngles = std::array<HighPrecNumber, DIM>>
  explicit ModePhaseTable(const IndexVec& mode_caps_in, const TwistAngles& twist_arg = {})
      : k_mesh_extent(toFixedArray<int, DIM>(mode_caps_in)), twist_shift_(toFixedArray<HighPrecNumber, DIM>(twist_arg))
  {
    const int max_mode  = *std::max_element(k_mesh_extent.begin(), k_mesh_extent.end());
    const size_t len = static_cast<size_t>(2 * max_mode + 1) * BATCH_LIMIT;
    c.resize(len);
    s.resize(len);
  }

  static constexpr size_t getBatchLimit() { return BATCH_LIMIT; }

  void accel_ops(const PeriodicCell& box_lattice, const SoaStorage<ELEM_TYPE, DIM>& soa_positions, size_t offset, size_t nb)
  {
    assert(nb <= BATCH_LIMIT);
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber phi[BATCH_LIMIT];
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber c1[BATCH_LIMIT];
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber s1[BATCH_LIMIT];
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber cn[BATCH_LIMIT];
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber sn[BATCH_LIMIT];
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber ct[BATCH_LIMIT];
    alignas(MC_SIMD_ALIGNMENT) HighPrecNumber st[BATCH_LIMIT];

    for (unsigned d = 0; d < DIM; ++d)
    {
      const int md          = k_mesh_extent[d];
      const HighPrecNumber td = twist_shift_[d];
      ELEM_TYPE* cd              = c.data(d);
      ELEM_TYPE* sd              = s.data(d);
      ELEM_TYPE* cos_zero          = cd + static_cast<size_t>(md) * BATCH_LIMIT;
      ELEM_TYPE* sin_zero          = sd + static_cast<size_t>(md) * BATCH_LIMIT;

      if (md == 0 && td == HighPrecNumber(0))
      {
        for (size_t p = 0; p < nb; ++p)
        {
          cos_zero[p] = ELEM_TYPE(1);
          sin_zero[p] = ELEM_TYPE(0);
        }
        continue;
      }

      for (size_t p = 0; p < nb; ++p)
        phi[p] = 0.0;
      for (unsigned a = 0; a < DIM; ++a)
      {
        const ELEM_TYPE* restrict coord_a = soa_positions.data(a) + offset;
        const HighPrecNumber ga      = TWO_PI_RAD * box_lattice.G(a, d);
#pragma omp simd
        for (size_t p = 0; p < nb; ++p)
          phi[p] += static_cast<HighPrecNumber>(coord_a[p]) * ga;
      }

      if (td == HighPrecNumber(0))
      {
        for (size_t p = 0; p < nb; ++p)
        {
          cos_zero[p] = ELEM_TYPE(1);
          sin_zero[p] = ELEM_TYPE(0);
        }
      }
      else
      {
        for (size_t p = 0; p < nb; ++p)
          cn[p] = td * phi[p];
        eval_unit_phase(static_cast<int>(nb), cn, ct, st);
        for (size_t p = 0; p < nb; ++p)
        {
          cos_zero[p] = static_cast<ELEM_TYPE>(ct[p]);
          sin_zero[p] = static_cast<ELEM_TYPE>(st[p]);
        }
      }
      if (md == 0)
        continue;

      eval_unit_phase(static_cast<int>(nb), phi, c1, s1);

      for (size_t p = 0; p < nb; ++p)
      {
        cn[p] = 1.0;
        sn[p] = 0.0;
      }

      if (td == HighPrecNumber(0))
      {
        for (int n = 1; n <= md; ++n)
        {
          ELEM_TYPE* restrict cos_pos = cd + static_cast<size_t>(md + n) * BATCH_LIMIT;
          ELEM_TYPE* restrict sin_pos = sd + static_cast<size_t>(md + n) * BATCH_LIMIT;
          ELEM_TYPE* restrict cos_neg = cd + static_cast<size_t>(md - n) * BATCH_LIMIT;
          ELEM_TYPE* restrict sin_neg = sd + static_cast<size_t>(md - n) * BATCH_LIMIT;
#pragma omp simd
          for (size_t p = 0; p < nb; ++p)
          {
            const HighPrecNumber cos_next = cn[p] * c1[p] - sn[p] * s1[p];
            const HighPrecNumber sin_next = cn[p] * s1[p] + sn[p] * c1[p];
            cn[p]                      = cos_next;
            sn[p]                      = sin_next;
            cos_pos[p]                   = static_cast<ELEM_TYPE>(cos_next);
            sin_pos[p]                   = static_cast<ELEM_TYPE>(sin_next);
            cos_neg[p]                   = static_cast<ELEM_TYPE>(cos_next);
            sin_neg[p]                   = static_cast<ELEM_TYPE>(-sin_next);
          }
        }
      }
      else
      {
        for (int n = 1; n <= md; ++n)
        {
          ELEM_TYPE* restrict cos_pos = cd + static_cast<size_t>(md + n) * BATCH_LIMIT;
          ELEM_TYPE* restrict sin_pos = sd + static_cast<size_t>(md + n) * BATCH_LIMIT;
          ELEM_TYPE* restrict cos_neg = cd + static_cast<size_t>(md - n) * BATCH_LIMIT;
          ELEM_TYPE* restrict sin_neg = sd + static_cast<size_t>(md - n) * BATCH_LIMIT;
#pragma omp simd
          for (size_t p = 0; p < nb; ++p)
          {
            const HighPrecNumber cos_next = cn[p] * c1[p] - sn[p] * s1[p];
            const HighPrecNumber sin_next = cn[p] * s1[p] + sn[p] * c1[p];
            cn[p]                      = cos_next;
            sn[p]                      = sin_next;
            cos_pos[p]                   = static_cast<ELEM_TYPE>(cos_next * ct[p] - sin_next * st[p]);
            sin_pos[p]                   = static_cast<ELEM_TYPE>(cos_next * st[p] + sin_next * ct[p]);
            cos_neg[p]                   = static_cast<ELEM_TYPE>(cos_next * ct[p] + sin_next * st[p]);
            sin_neg[p]                   = static_cast<ELEM_TYPE>(cos_next * st[p] - sin_next * ct[p]);
          }
        }
      }
    }
  }

  inline void evalPhasesBlock(const FixedVector<int, DIM>& index_vec,
                        size_t nb,
                        ELEM_TYPE (&real_dest)[BATCH_LIMIT],
                        ELEM_TYPE (&imag_dest)[BATCH_LIMIT]) const
  {
    assert(nb <= BATCH_LIMIT);
    std::array<const ELEM_TYPE*, DIM> cp;
    std::array<const ELEM_TYPE*, DIM> sp;
    for (unsigned d = 0; d < DIM; ++d)
    {
      const size_t offset = static_cast<size_t>(index_vec[d] + k_mesh_extent[d]) * BATCH_LIMIT;
      cp[d]               = c.data(d) + offset;
      sp[d]               = s.data(d) + offset;
    }
#pragma omp simd
    for (size_t p = 0; p < nb; ++p)
    {
      ELEM_TYPE cr = ELEM_TYPE(1);
      ELEM_TYPE ci = ELEM_TYPE(0);
      for (unsigned d = 0; d < DIM; ++d)
      {
        const ELEM_TYPE cd = cp[d][p];
        const ELEM_TYPE sd = sp[d][p];
        const ELEM_TYPE nc = cr * cd - ci * sd;
        ci            = cr * sd + ci * cd;
        cr            = nc;
      }
      real_dest[p] = cr;
      imag_dest[p] = ci;
    }
  }

  inline void sumPhases(const FixedVector<int, DIM>& index_vec, size_t nb, ELEM_TYPE& sum_real, ELEM_TYPE& sum_imag) const
  {
    std::array<const ELEM_TYPE*, DIM> cp;
    std::array<const ELEM_TYPE*, DIM> sp;
    for (unsigned d = 0; d < DIM; ++d)
    {
      const size_t offset = static_cast<size_t>(index_vec[d] + k_mesh_extent[d]) * BATCH_LIMIT;
      cp[d]               = c.data(d) + offset;
      sp[d]               = s.data(d) + offset;
    }
    ELEM_TYPE sr = 0;
    ELEM_TYPE si = 0;
#pragma omp simd reduction(+ : sr, si)
    for (size_t p = 0; p < nb; ++p)
    {
      ELEM_TYPE cr = ELEM_TYPE(1);
      ELEM_TYPE ci = ELEM_TYPE(0);
      for (unsigned d = 0; d < DIM; ++d)
      {
        const ELEM_TYPE cd = cp[d][p];
        const ELEM_TYPE sd = sp[d][p];
        const ELEM_TYPE nc = cr * cd - ci * sd;
        ci            = cr * sd + ci * cd;
        cr            = nc;
      }
      sr += cr;
      si += ci;
    }
    sum_real = sr;
    sum_imag = si;
  }

private:
  const std::array<int, DIM> k_mesh_extent;
  const std::array<HighPrecNumber, DIM> twist_shift_;
  SoaStorage<ELEM_TYPE, DIM> c;
  SoaStorage<ELEM_TYPE, DIM> s;
};
}

#endif
