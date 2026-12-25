

#ifndef SIMLIB_BLENDREP_CPLX_H
#define SIMLIB_BLENDREP_CPLX_H

#include "MCWaveFunctions/SplineSetFactory/AtomCenteredSplines.h"
#include "CPU/VECTORIZED/inner_product.hpp"
#include "SplineOrbitalSet.h"

namespace simlib
{
template<typename SPLINEIMPL>
class BlendRepCplx : public SPLINEIMPL, private AtomCenteredSplines<typename SPLINEIMPL::SplineCoefType>
{
public:
  using SplineImplType       = SPLINEIMPL;
  using BLENDBASE       = AtomCenteredSplines<typename SPLINEIMPL::SplineCoefType>;
  using ST               = typename SPLINEIMPL::SplineCoefType;
  using SplineCoefType         = typename SPLINEIMPL::SplineCoefType;
  using SpaceVec        = typename SPLINEIMPL::SpaceVec;
  using SplineStruct = typename SPLINEIMPL::SplineStruct;
  using WorkFloatType         = typename SPLINEIMPL::WorkFloatType;
  using typename SPLINEIMPL::TripleDerivVector;
  using typename SPLINEIMPL::OrbitalGradTable;
  using typename SPLINEIMPL::SpatialDeriv;
  using typename SPLINEIMPL::OrbitalGradients;
  using typename SPLINEIMPL::SecondDerivVector;
  using typename SPLINEIMPL::OffloadBatchVDLArray;
  using typename SPLINEIMPL::OrbitalValueTable;
  using typename SPLINEIMPL::ValueType;
  using typename SPLINEIMPL::OrbitalValues;

private:
  using typename BLENDBASE::SpatialZone;

  OrbitalValues psi_atom, d2psi_atom;
  OrbitalGradients dpsi_atom;
  Table2D<ST, simd_default_allocator<ST>> multi_center_values;
  typename BLENDBASE::LocationBlendInfo info;

  using SPLINEIMPL::myG;
  using SPLINEIMPL::myH;
  using SPLINEIMPL::myL;
  using SPLINEIMPL::myV;

public:
  BlendRepCplx(const std::string& buffer_label,
                size_t size,
                const PeriodicCell& unit_lattice,
                std::unique_ptr<SplineBlockBase<ST>>&& multi_spline)
      : SPLINEIMPL(buffer_label, size, unit_lattice, std::move(multi_spline))
  {}

  BLENDBASE& getBlendBase() { return *this; }

  bool acceptsRotation() const override { return SPLINEIMPL::acceptsRotation(); }
  void snapshotParamsForRotation() override
  {
    SPLINEIMPL::snapshotParamsForRotation();
    BLENDBASE::snapshotParamsForRotation();
  }
  void rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy) override
  {
    SPLINEIMPL::rotateOrbitals(rot_unitary, reuse_saved_copy);
    BLENDBASE::rotateOrbitals(rot_unitary, reuse_saved_copy);
  }

  std::string classIdentifier() const final { return "Hybrid" + SPLINEIMPL::classIdentifier(); }
  std::string getTypeTag() const final { return "Hybrid" + SPLINEIMPL::getTypeTag(); }
  bool supportsDeviceOffload() const final { return false; }

  std::unique_ptr<ORBITALSet> makeReplica() const override { return std::make_unique<BlendRepCplx>(*this); }

  void evaluateValuesOnly(const ParticleSystem& P, const int iat, OrbitalValues& psi) override
  {
    BLENDBASE::evaluate_value(P, iat, myV, info);
    if (info.hybrid_zone == SpatialZone::EXTERIOR)
      SPLINEIMPL::evaluateValuesOnly(P, iat, psi);
    else if (info.hybrid_zone == SpatialZone::INTERIOR)
      SPLINEIMPL::assign_value(P.effectivePos(iat), myV, psi, 0, myV.size() / 2);
    else
    {
      psi_atom.resize(psi.size());
      SPLINEIMPL::assign_value(P.effectivePos(iat), myV, psi_atom, 0, myV.size() / 2);
      SPLINEIMPL::evaluateValuesOnly(P, iat, psi);
      BLENDBASE::blend_v(psi, psi_atom, info.f);
    }
  }


  void computeDetRatios(const ProbeParticleSet& VP,
                         OrbitalValues& psi,
                         const OrbitalValues& inverse_vec,
                         std::vector<ValueType>& ratio_values) override
  {
    if (VP.isSphericalQuadrature() && BLENDBASE::is_VP_batchable(VP))
    {
      psi_atom.resize(psi.size());
      if (multi_center_values.rows() < VP.particleCount())
        multi_center_values.resize(VP.particleCount(), myV.size());
      BLENDBASE::fillBatchValuesC2X(VP, multi_center_values, info);
      for (int iat = 0; iat < VP.particleCount(); ++iat)
      {
        if (info.hybrid_zone == SpatialZone::EXTERIOR)
          SPLINEIMPL::evaluateValuesOnly(VP, iat, psi);
        else if (info.hybrid_zone == SpatialZone::INTERIOR)
        {
          Vector<ST, simd_default_allocator<ST>> rowView_one(multi_center_values[iat], myV.size());
          SPLINEIMPL::assign_value(VP.R[iat], rowView_one, psi, 0, myV.size() / 2);
        }
        else
        {
          Vector<ST, simd_default_allocator<ST>> rowView_one(multi_center_values[iat], myV.size());
          SPLINEIMPL::assign_value(VP.R[iat], rowView_one, psi_atom, 0, myV.size() / 2);
          SPLINEIMPL::evaluateValuesOnly(VP, iat, psi);
          BLENDBASE::blend_v(psi, psi_atom, info.f);
        }
        ratio_values[iat] = simd::dot(psi.data(), inverse_vec.data(), psi.size());
      }
    }
    else
    {
      for (int iat = 0; iat < VP.particleCount(); ++iat)
      {
        evaluateValuesOnly(VP, iat, psi);
        ratio_values[iat] = simd::dot(psi.data(), inverse_vec.data(), psi.size());
      }
    }
  }

  void batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                            const RefListWithHead<const ProbeParticleSet>& vp_group,
                            const RefList<OrbitalValues>& trial_wf_list,
                            const std::vector<const ValueType*>& inverseRowPtrs,
                            std::vector<std::vector<ValueType>>& ratio_vec_list) const final
  { SplineOrbitalSet::batch_computeDetRatios(orbital_list, vp_group, trial_wf_list, inverseRowPtrs, ratio_vec_list); }

  void evaluateVdl(const ParticleSystem& P, const int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) override
  {
    BLENDBASE::evaluate_vdl(P, iat, myV, myG, myL, info);
    if (info.hybrid_zone == SpatialZone::EXTERIOR)
      SPLINEIMPL::evaluateVdl(P, iat, psi, grad_psi, laplacian_psi);
    else if (info.hybrid_zone == SpatialZone::INTERIOR)
      SPLINEIMPL::assign_vdl_from_l(P.effectivePos(iat), psi, grad_psi, laplacian_psi);
    else
    {
      psi_atom.resize(psi.size());
      dpsi_atom.resize(psi.size());
      d2psi_atom.resize(psi.size());
      SPLINEIMPL::assign_vdl_from_l(P.effectivePos(iat), psi_atom, dpsi_atom, d2psi_atom);
      SPLINEIMPL::evaluateVdl(P, iat, psi, grad_psi, laplacian_psi);
      BLENDBASE::blend_vdl(psi, grad_psi, laplacian_psi, psi_atom, dpsi_atom, d2psi_atom, info);
    }
  }

  void batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orb_set_list,
                      const RefListWithHead<ParticleSystem>& particle_list,
                      int iat,
                      const RefList<OrbitalValues>& value_vec_list,
                      const RefList<OrbitalGradients>& psi_gradient_refs,
                      const RefList<OrbitalValues>& hess_vec_list) const final
  { SplineOrbitalSet::batch_evaluateVDL(orb_set_list, particle_list, iat, value_vec_list, psi_gradient_refs, hess_vec_list); }

  void batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                      const RefListWithHead<ParticleSystem>& particle_list,
                                      int iat,
                                      const std::vector<const ValueType*>& inverseRowPtrs,
                                      OffloadBatchVDLArray& batch_vdl_arr,
                                      std::vector<ValueType>& ratio_values,
                                      std::vector<SpatialDeriv>& particle_gradient) const final
  { SplineOrbitalSet::batch_evaluateVDLandDetRatioGrads(orbital_list, particle_list, iat, inverseRowPtrs, batch_vdl_arr, ratio_values, particle_gradient); }

  void evaluateVDH(const ParticleSystem& P,
                   const int iat,
                   OrbitalValues& psi,
                   OrbitalGradients& grad_psi,
                   SecondDerivVector& hessians_out) override
  {
    RUN_ABORT("BlendRepCplx::evaluate_vdh not implemented!");
    BLENDBASE::evaluate_vdh(P, iat, myV, myG, myH, info);
    if (info.hybrid_zone == SpatialZone::EXTERIOR)
      SPLINEIMPL::evaluateVDH(P, iat, psi, grad_psi, hessians_out);
    else
      SPLINEIMPL::assign_vdh(P.effectivePos(iat), psi, grad_psi, hessians_out, 0, myV.size() / 2);
  }

  void evaluateVDHDH(const ParticleSystem& P,
                     const int iat,
                     OrbitalValues& psi,
                     OrbitalGradients& grad_psi,
                     SecondDerivVector& hessians_out,
                     TripleDerivVector& third_derivs) override
  { RUN_ABORT("BlendRepCplx::evaluate_vdhdh not implemented!"); }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) final
  {
    SplineOrbitalSet::evaluate_by_particle(P, first, last, log_slater_value, grad_logdet, laplacian_logdet);
  }

  template<class ST>
  friend class BlendRepSetLoader;
  template<class ST>
  friend class SplineCoefficientReader;
  friend class SplineCoefReader;
};

}
#endif
