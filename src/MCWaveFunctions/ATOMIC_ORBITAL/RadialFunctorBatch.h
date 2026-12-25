

#ifndef SIMLIB_RADIAL_FUNCTOR_BATCH_H
#define SIMLIB_RADIAL_FUNCTOR_BATCH_H

#include "ConfigDefs.h"
#include "MathKernels/Radial/ExpBasisSet.h"
#include "MathKernels/Radial/ContractedRadialSet.h"
#include "Transport/MpiContextHolder.h"
#include "StringHelpers.hpp"
#include "hdf/h5io_store.h"

namespace simlib
{
template<typename FN>
struct RadialFunctorBatch
{
  using WorkFloatType       = typename FN::component_type;
  using GridBaseAlias       = LogSpacingParams<WorkFloatType>;
  using radial_functor_type    = FN;
  using DeviceArray2D = NdArray<WorkFloatType, 2, PageLockedMappedAllocator<WorkFloatType>>;
  using DeviceArray3D = NdArray<WorkFloatType, 3, PageLockedMappedAllocator<WorkFloatType>>;
  using DeviceArray4D = NdArray<WorkFloatType, 4, PageLockedMappedAllocator<WorkFloatType>>;
  simd_vector<std::unique_ptr<radial_functor_type>> Rnl;

  RadialFunctorBatch() = default;
  RadialFunctorBatch(const RadialFunctorBatch& other)
  {
    Rnl.reserve(other.Rnl.size());
    for (size_t i = 0; i < other.Rnl.size(); ++i)
      Rnl.push_back(std::make_unique<radial_functor_type>(*other.Rnl[i]));
  }

  inline void tally_walker_energies(WorkFloatType r, WorkFloatType* restrict u)
  {
    for (size_t i = 0, n = Rnl.size(); i < n; ++i)
      u[i] = Rnl[i]->f(r);
  }

  inline void tally_walker_energies(WorkFloatType r, WorkFloatType* restrict u, WorkFloatType* restrict du, WorkFloatType* restrict d2u)
  {
    const WorkFloatType inv_radius = WorkFloatType(1) / r;
    for (size_t i = 0, n = Rnl.size(); i < n; ++i)
    {
      Rnl[i]->computeValueDerivs(r, inv_radius);
      u[i]   = Rnl[i]->Y;
      du[i]  = Rnl[i]->dY;
      d2u[i] = Rnl[i]->d2Y;
    }
  }

  inline void tally_walker_energies(WorkFloatType r,
                       WorkFloatType* restrict u,
                       WorkFloatType* restrict du,
                       WorkFloatType* restrict d2u,
                       WorkFloatType* restrict d3u)
  {
    const WorkFloatType inv_radius = WorkFloatType(1) / r;
    for (size_t i = 0, n = Rnl.size(); i < n; ++i)
    {
      Rnl[i]->computeUpToThirdDeriv(r, inv_radius);
      u[i]   = Rnl[i]->Y;
      du[i]  = Rnl[i]->dY;
      d2u[i] = Rnl[i]->d2Y;
      d3u[i] = Rnl[i]->d3Y;
    }
  }

  inline void evaluate_in_batch(DeviceArray2D& r, DeviceArray3D& u, WorkFloatType CutoffRadius) const
  {
    r.syncFromDevice();

    const size_t electronTotal = r.size(0);
    const size_t NImages  = r.size(1);
    assert(electronTotal == u.size(0));
    assert(NImages == u.size(1));
    const size_t numRadial = u.size(2);
    const size_t nR   = electronTotal * NImages;

    for (size_t i_e = 0; i_e < electronTotal; i_e++)
      for (size_t image_idx = 0; image_idx < NImages; image_idx++)
        if (r(i_e, image_idx) >= CutoffRadius)
          for (size_t i = 0, n = Rnl.size(); i < n; ++i)
            u(i_e, image_idx, i) = 0.0;
        else
          for (size_t i = 0, n = Rnl.size(); i < n; ++i)
            u(i_e, image_idx, i) = Rnl[i]->f(r(i_e, image_idx));

    u.syncToDevice();
  }

  inline WorkFloatType outermost_radius() const
  {
    constexpr WorkFloatType r0(100);
    return r0;
  }

  inline void batched_evaluateVdl(DeviceArray2D& r, DeviceArray4D& vgl, WorkFloatType CutoffRadius) const
  {
    r.syncFromDevice();
    const size_t electronTotal = r.size(0);
    const size_t NImages  = r.size(1);
    assert(3 == vgl.size(0));
    assert(electronTotal == vgl.size(1));
    assert(NImages == vgl.size(2));
    const size_t numRadial = vgl.size(3);
    const size_t nR   = electronTotal * NImages;
    assert(numRadial == Rnl.size());

    auto* real_out_ptr   = r.data();
    auto* radial_value_ptr   = vgl.ptr_at(0, 0, 0, 0);
    auto* gradient_ptr  = vgl.ptr_at(2, 0, 0, 0);
    auto* laplacian_ptr = vgl.ptr_at(1, 0, 0, 0);

    for (size_t ir = 0; ir < nR; ir++)
    {
      if (real_out_ptr[ir] >= CutoffRadius)
      {
        for (size_t i = 0; i < numRadial; ++i)
        {
          radial_value_ptr[ir * numRadial + i]   = 0.0;
          gradient_ptr[ir * numRadial + i]  = 0.0;
          laplacian_ptr[ir * numRadial + i] = 0.0;
        }
      }
      else
      {
        const WorkFloatType r    = real_out_ptr[ir];
        const WorkFloatType inv_radius = WorkFloatType(1) / r;
        for (size_t i = 0; i < numRadial; ++i)
        {
          Rnl[i]->computeValueDerivs(r, inv_radius);
          radial_value_ptr[ir * numRadial + i]   = Rnl[i]->Y;
          gradient_ptr[ir * numRadial + i]  = inv_radius * Rnl[i]->dY;
          laplacian_ptr[ir * numRadial + i] = Rnl[i]->d2Y;
        }
      }
    }
    vgl.syncToDevice();
  }
};

template<typename COT>
class RadialSplineBuilder;

template<typename FN, typename SH>
class RadialSplineBuilder<CenterOrbitalSet<RadialFunctorBatch<FN>, SH>> : public MpiContextHolder
{
public:
  using COT             = CenterOrbitalSet<RadialFunctorBatch<FN>, SH>;
  using RadialFunctorBatch_t = RadialFunctorBatch<FN>;
  using radial_functor_type     = typename RadialFunctorBatch_t::radial_functor_type;

  bool NormApplied;
  COT& m_atomic_basis;

  RadialSplineBuilder(MpiContext& comm, COT& aos) : MpiContextHolder(comm), NormApplied(true), m_atomic_basis(aos) {}

  bool put(xmlNodePtr cur)
  {
    const std::string a(lowercaseCopy(readAttrString(cur, "apply_norm")));
    if (a == "no")
      NormApplied = false;
    return true;
  }

  bool attachGrid(xmlNodePtr cur, const std::string& radial_kind) { return true; }

  bool attachGridH5(h5io_store& hin) { return true; }

  bool addRadialFunctor(xmlNodePtr cur, const std::string& radial_kind, const NlmsTuple& qnumbers)
  {
    auto new_radial = std::make_unique<radial_functor_type>(qnumbers[q_l], NormApplied);
    new_radial->loadBasisGroup(cur);

    m_atomic_basis.RadialIdMap.push_back(qnumbers);
    m_atomic_basis.RadialSplineSet.Rnl.push_back(std::move(new_radial));
    return true;
  }

  bool addRadialFunctorH5(h5io_store& hin, const std::string& radial_kind, const NlmsTuple& qnumbers)
  {
    auto new_radial = std::make_unique<radial_functor_type>(qnumbers[q_l], NormApplied);
    new_radial->loadBasisGroupH5(hin, mpiContext);

    m_atomic_basis.RadialIdMap.push_back(qnumbers);
    m_atomic_basis.RadialSplineSet.Rnl.push_back(std::move(new_radial));

    return true;
  }

  bool ignoreNumericalOpen(xmlNodePtr cur) { return true; }

  void closeOutBlock()
  {
    m_atomic_basis.setRadialLimit(0);
  }
};
}
#endif
