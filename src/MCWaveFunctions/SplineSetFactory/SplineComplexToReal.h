

#ifndef SIMLIB_SPLINE_COMPLEX_TO_REAL_OMPTARGET_H
#define SIMLIB_SPLINE_COMPLEX_TO_REAL_OMPTARGET_H

#include <cstddef>
#include <memory>
#include "MCWaveFunctions/SplineSetFactory/SplineOrbitalSet.h"
#include "CoreSoA/SoaStorage.h"
#include "spline_kernels/MultiUsplineOffloadMapper.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "MiscTools/TimerRegistry.h"
#include <WorkspaceHandle.h>
#include "OffloadBatchBuffers.h"
#include <cstdint>

namespace simlib
{
template<typename T>
class MultiUsplineOffloadMapperBase;

template<typename ST>
class SplineComplexToReal : public SplineOrbitalSet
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
  using PinnedCoefVector  = Vector<ST, PageLockedMappedAllocator<ST>>;
  using PinnedValueVector = Vector<TT, PageLockedMappedAllocator<TT>>;

  WallTimer& offload_stopwatch_;
  int complexBandCount;

  std::shared_ptr<DeviceVector<ST>> kvec_gram_offload;
  std::shared_ptr<DevicePosVector<ST>> kvec_cart_offload;
  std::shared_ptr<DeviceVector<ST>> band_table_offload;
  const std::shared_ptr<DeviceVector<ST>> recip_metric_offload;
  const std::shared_ptr<DeviceVector<ST>> frame_table_offload;

  WorkspaceHandle<OffloadBatchBuffers<ST, TT>> batch_mem_handle_;

  Table2D<TT, PageLockedMappedAllocator<TT>> team_ratio_buffer;
  PinnedCoefVector device_scratch;
  PinnedValueVector eval_scratch;
  PinnedValueVector inverse_pos_buffer;
  PinnedCoefVector packed_pos_buffer;

  void evaluateVdlMultiPos(const PinnedCoefVector& packed_pos_buffer,
                           const RefList<OrbitalValues>& value_vec_list,
                           const RefList<OrbitalGradients>& psi_gradient_refs,
                           const RefList<OrbitalValues>& hess_vec_list,
                           PinnedCoefVector& device_scratch,
                           PinnedValueVector& eval_scratch) const;

protected:
  const std::shared_ptr<SplineBlockBase<ST>> SplineStore;
  const std::shared_ptr<MultiUsplineOffloadMapperBase<ST>> device_mirror_;
  alignedVec_type myV;
  alignedVec_type myL;
  grad_soa_type myG;
  hess_soa_type myH;
  third_soa_type third_deriv_store;

public:
  SplineComplexToReal(const std::string& buffer_label,
            size_t size,
            const PeriodicCell& unit_lattice,
            std::unique_ptr<SplineBlockBase<ST>>&& multi_spline,
            std::unique_ptr<MultiUsplineOffloadMapperBase<ST>> offload_evaluator = nullptr);

  SplineComplexToReal(const SplineComplexToReal& in);

  virtual std::string classIdentifier() const override { return "SplineComplexToReal"; }
  virtual std::string getTypeTag() const override { return "SplineComplexToReal"; }
  virtual bool supportsDeviceOffload() const override { return bool(device_mirror_); }

  void registerResources(WorkspacePool& resource_bundle) const override
  { auto resource_slot = resource_bundle.registerWorkspace(std::make_unique<OffloadBatchBuffers<ST, TT>>()); }

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override;

  std::unique_ptr<ORBITALSet> makeReplica() const override { return std::make_unique<SplineComplexToReal>(*this); }

  void reserveBandStorage(size_t n) override;

  void finishConstruction() override;

  void resize_kpoint_storage() override;

  void assign_value(const SpaceVec& r, const alignedVec_type& myV, OrbitalValues& psi, int first, int last) const;

  virtual void evaluateValuesOnly(const ParticleSystem& P, const int iat, OrbitalValues& psi) override;

  virtual void computeDetRatios(const ProbeParticleSet& VP,
                                 OrbitalValues& psi,
                                 const OrbitalValues& inverse_vec,
                                 std::vector<ValueType>& ratio_values) override;

  virtual void batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                    const RefListWithHead<const ProbeParticleSet>& vp_group,
                                    const RefList<OrbitalValues>& trial_wf_list,
                                    const std::vector<const ValueType*>& inverseRowPtrs,
                                    std::vector<std::vector<ValueType>>& ratio_vec_list) const override;

  void assign_vdl(const SpaceVec& r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi, int first, int last)
      const;

  void assign_vdl_from_l(const SpaceVec& r, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi);

  virtual void evaluateVdl(const ParticleSystem& P,
                           const int iat,
                           OrbitalValues& psi,
                           OrbitalGradients& grad_psi,
                           OrbitalValues& laplacian_psi) override;

  virtual void batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orb_set_list,
                              const RefListWithHead<ParticleSystem>& particle_list,
                              int iat,
                              const RefList<OrbitalValues>& value_vec_list,
                              const RefList<OrbitalGradients>& psi_gradient_refs,
                              const RefList<OrbitalValues>& hess_vec_list) const override;

  virtual void batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                              const RefListWithHead<ParticleSystem>& particle_list,
                                              int iat,
                                              const std::vector<const ValueType*>& inverseRowPtrs,
                                              OffloadBatchVDLArray& batch_vdl_arr,
                                              std::vector<ValueType>& ratio_values,
                                              std::vector<SpatialDeriv>& particle_gradient) const override;

  void assign_vdh(const SpaceVec& r,
                  OrbitalValues& psi,
                  OrbitalGradients& grad_psi,
                  SecondDerivVector& hessians_out,
                  int first,
                  int last) const;

  virtual void evaluateVDH(const ParticleSystem& P,
                           const int iat,
                           OrbitalValues& psi,
                           OrbitalGradients& grad_psi,
                           SecondDerivVector& hessians_out) override;

  void assign_vdhdh(const SpaceVec& r,
                    OrbitalValues& psi,
                    OrbitalGradients& grad_psi,
                    SecondDerivVector& hessians_out,
                    TripleDerivVector& third_derivs,
                    int first = 0,
                    int last  = -1) const;

  virtual void evaluateVDHDH(const ParticleSystem& P,
                             const int iat,
                             OrbitalValues& psi,
                             OrbitalGradients& grad_psi,
                             SecondDerivVector& hessians_out,
                             TripleDerivVector& third_derivs) override;

  virtual void evaluate_by_particle(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    OrbitalValueTable& log_slater_value,
                                    OrbitalGradTable& grad_logdet,
                                    OrbitalValueTable& laplacian_logdet) override;

  friend class SplineCoefficientReader<ST>;
  friend class SplineCoefReader;
};

extern template class SplineComplexToReal<float>;
extern template class SplineComplexToReal<double>;

}
#endif
