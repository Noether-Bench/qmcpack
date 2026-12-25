

#ifndef SIMLIB_SPLINE_REAL_TO_REAL_H
#define SIMLIB_SPLINE_REAL_TO_REAL_H

#include <memory>
#include "SplineSetFactory/SplineOrbitalSet.h"
#include "CoreSoA/SoaStorage.h"
#include "spline_kernels/SplineBlockBase.hpp"
#include "MiscTools/SplitEvenly.h"
#include <WorkspaceHandle.h>
#include "OffloadBatchBuffers.h"

namespace simlib
{
template<typename T>
class MultiUsplineOffloadMapperBase;

template<typename ST>
class SplineRealToReal : public SplineOrbitalSet
{
public:
  using SplineTable       = typename spline_storage_traits<ST, 3>::SplineTable;
  using BoundaryKind           = typename spline_storage_traits<ST, 3>::BoundaryKind;
  using SplineCoefType         = ST;
  using SpaceVec        = FixedVector<ST, 3>;
  using SplineStruct = UniformSpline_3d_d;
  using TT = typename SplineOrbitalSet::ValueType;
  using SplineOrbitalSet::TripleDerivVector;
  using SplineOrbitalSet::OrbitalGradients;
  using SplineOrbitalSet::SecondDerivVector;
  using SplineOrbitalSet::OrbitalValues;

  using alignedVec_type  = Vector<ST, simd_default_allocator<ST>>;
  using grad_soa_type  = SoaStorage<ST, 3>;
  using hess_soa_type  = SoaStorage<ST, 6>;
  using third_soa_type = SoaStorage<ST, 10>;

  template<typename DT>
  using DeviceVector = Vector<DT, AlignedMappedAllocator<DT>>;
  template<typename DT>
  using DevicePosVector = SoaStorage<DT, 3, AlignedMappedAllocator<DT>>;

private:
  WallTimer& offload_stopwatch_;
  bool AtGammaPoint;
  const FullTensor<ST, 3> GGt;
  const std::shared_ptr<DeviceVector<ST>> frame_table_offload;
  WorkspaceHandle<OffloadBatchBuffers<ST, TT>> batch_mem_handle_;

  std::shared_ptr<std::vector<ST>> saved_coefs_;

protected:
  const std::shared_ptr<SplineBlockBase<ST>> SplineStore;
  const std::shared_ptr<MultiUsplineOffloadMapperBase<ST>> device_mirror_;
  alignedVec_type myV;
  alignedVec_type myL;
  grad_soa_type myG;
  hess_soa_type myH;
  third_soa_type third_deriv_store;

public:
  SplineRealToReal(const std::string& buffer_label,
            size_t size,
            const PeriodicCell& unit_lattice,
            std::unique_ptr<SplineBlockBase<ST>>&& multi_spline,
            std::unique_ptr<MultiUsplineOffloadMapperBase<ST>> offload_evaluator = nullptr);
  SplineRealToReal(const SplineRealToReal& in);
  std::unique_ptr<ORBITALSet> makeReplica() const override { return std::make_unique<SplineRealToReal>(*this); }

  bool acceptsRotation() const override { return true; }

  void registerResources(WorkspacePool& resource_bundle) const override
  { auto resource_slot = resource_bundle.registerWorkspace(std::make_unique<OffloadBatchBuffers<ST, TT>>()); }

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override
  {
    assert(this == &orbital_list.getHead());
    auto& phi_head          = orbital_list.getDowncastHead<SplineRealToReal>();
    phi_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<OffloadBatchBuffers<ST, TT>>();
  }

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override
  {
    assert(this == &orbital_list.getHead());
    auto& phi_head = orbital_list.getDowncastHead<SplineRealToReal>();
    resource_bundle.returnWorkspace(phi_head.batch_mem_handle_);
  }

  virtual std::string getTypeTag() const override { return "SplineRealToReal"; }

  virtual std::string classIdentifier() const override { return "SplineRealToReal"; }

  virtual bool supportsDeviceOffload() const override { return bool(device_mirror_); }

  void snapshotParamsForRotation() override;

  void rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy) override;

  inline void reserveBandStorage(size_t n) override
  {
    size_kpoint_arrays(n);
    const size_t aligned_extent = paddedElemCount<ST>(n);
    myV.resize(aligned_extent);
    myG.resize(aligned_extent);
    myL.resize(aligned_extent);
    myH.resize(aligned_extent);
    third_deriv_store.resize(aligned_extent);

    AtGammaPoint = ((GridShift[0] == 0) && (GridShift[1] == 0) && (GridShift[2] == 0));
  }

  void finishConstruction() override;

  inline int mapToUnitCell(const SpaceVec& r, SpaceVec& ru) const
  {
    ru          = cell_lattice_.toLattice(r);
    int image_sign = 0;
    for (int i = 0; i < D; i++)
      if (-std::numeric_limits<ST>::epsilon() < ru[i] && ru[i] < 0)
        ru[i] = ST(0.0);
      else
      {
        ST img = std::floor(ru[i]);
        ru[i] -= img;
        image_sign += GridShift[i] * (int)img;
      }
    return image_sign;
  }

  void assign_value(int image_sign, const alignedVec_type& myV, OrbitalValues& psi, int first, int last) const;

  void evaluateValuesOnly(const ParticleSystem& P, const int iat, OrbitalValues& psi) override;

  void computeDetRatios(const ProbeParticleSet& VP,
                         OrbitalValues& psi,
                         const OrbitalValues& inverse_vec,
                         std::vector<TT>& ratio_values) override;

  void batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                            const RefListWithHead<const ProbeParticleSet>& vp_group,
                            const RefList<OrbitalValues>& trial_wf_list,
                            const std::vector<const ValueType*>& inverseRowPtrs,
                            std::vector<std::vector<ValueType>>& ratio_vec_list) const override;

  void assign_vdl(int image_sign, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi, int first, int last) const;

  void assign_vdl_from_l(int image_sign, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi);

  void evaluateVdl(const ParticleSystem& P,
                   const int iat,
                   OrbitalValues& psi,
                   OrbitalGradients& grad_psi,
                   OrbitalValues& laplacian_psi) override;

  void batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                      const RefListWithHead<ParticleSystem>& particle_list,
                                      int iat,
                                      const std::vector<const ValueType*>& inverseRowPtrs,
                                      OffloadBatchVDLArray& batch_vdl_arr,
                                      std::vector<ValueType>& ratio_values,
                                      std::vector<SpatialDeriv>& particle_gradient) const override;

  void assign_vdh(int image_sign, OrbitalValues& psi, OrbitalGradients& grad_psi, SecondDerivVector& hessians_out, int first, int last)
      const;

  void evaluateVDH(const ParticleSystem& P,
                   const int iat,
                   OrbitalValues& psi,
                   OrbitalGradients& grad_psi,
                   SecondDerivVector& hessians_out) override;

  void assign_vdhdh(int image_sign,
                    OrbitalValues& psi,
                    OrbitalGradients& grad_psi,
                    SecondDerivVector& hessians_out,
                    TripleDerivVector& third_derivs,
                    int first = 0,
                    int last  = -1) const;

  void evaluateVDHDH(const ParticleSystem& P,
                     const int iat,
                     OrbitalValues& psi,
                     OrbitalGradients& grad_psi,
                     SecondDerivVector& hessians_out,
                     TripleDerivVector& third_derivs) override;

  friend class SplineCoefficientReader<ST>;
  friend class SplineCoefReader;
};

extern template class SplineRealToReal<float>;
extern template class SplineRealToReal<double>;

}
#endif
