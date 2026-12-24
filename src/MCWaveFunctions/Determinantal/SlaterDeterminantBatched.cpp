

#include "SlaterDeterminantBatched.h"
#include <algorithm>
#include <cassert>
#include "MCWaveFunctions/Determinantal/PendingUpdateBatched.h"
#include "MathKernels/InvDetKernels.h"
#include "CPU/BLAS.hpp"
#include "CoreContainers/CoreMatrix.h"
#include "MathKernels/DenseMatOps.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#ifndef MC_COMPLEX
#include "MCWaveFunctions/OrbitalSets/RotatedOrbitals.h"
#endif
#include "CPU/VECTORIZED/inner_product.hpp"
#include "SlaterMatrixInverterOMPTarget.hpp"
#include "SlaterMatrixInverterCUDA.hpp"

namespace simlib
{

template<BackendKind PL, typename VT>
struct RowUpdaterSelector;

template<typename VT>
struct RowUpdaterSelector<BackendKind::OPENMP_OFFLOAD, VT>
{
  using RowUpdater = PendingUpdateBatched<BackendKind::OPENMP_OFFLOAD, VT>;
};

template<typename VT>
struct RowUpdaterSelector<BackendKind::CUDA, VT>
{
  using RowUpdater = PendingUpdateBatched<BackendKind::CUDA, VT>;
};


template<BackendKind UPDATER_PLAT, typename FULL_VALUE, typename VT>
struct InverterTypeSelector
{
  using InverterType = SlaterMatrixInverterOMPTarget<FULL_VALUE, VT>;
};

template<typename FULL_VALUE, typename VT>
struct InverterTypeSelector<BackendKind::CUDA, FULL_VALUE, VT>
{
  using InverterType = SlaterMatrixInverterCUDA<FULL_VALUE, VT>;
};

template<BackendKind PL, typename VT, typename FULL_VALUE>
struct SlaterDeterminantBatched<PL, VT, FULL_VALUE>::SlaterDeterminantBatchedMultiWalkerResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  { return std::make_unique<SlaterDeterminantBatchedMultiWalkerResource>(*this); }

  SlaterMatrixInverter<FULL_VALUE, VT>& get_device_inverter() { return *device_inverter_; }

  SlaterDeterminantBatchedMultiWalkerResource(InverterKind inverter_kind)
      : ReusableObject("SlaterDeterminantBatched"), inverter_kind_(inverter_kind)
  {
    if (inverter_kind_ == InverterKind::ON_DEVICE)
      device_inverter_ = std::make_unique<typename InverterTypeSelector<PL, FULL_VALUE, VT>::InverterType>();
    else
      device_inverter_ = std::make_unique<SlaterMatrixInverterOMPTarget<FULL_VALUE, VT>>();
  }

  SlaterDeterminantBatchedMultiWalkerResource(const SlaterDeterminantBatchedMultiWalkerResource& other)
      : SlaterDeterminantBatchedMultiWalkerResource(other.inverter_kind_)
  {}

  MirroredVector<LogPsiValue> log_det_vec;
  OffloadBatchVDLArray batch_vdl_arr;
  std::vector<NumScalar> candidate_ratio_list;
  std::vector<GradientVec> candidate_grad_list;
  std::vector<NumScalar> candidate_spin_grad_list;
  StagedMatrix<ComplexNum> batch_spin_deriv;
  RefList<MirroredMatrix<NumScalar>> slater_inverse_refs;
  typename RowUpdaterSelector<PL, VT>::RowUpdater det_row_updater;

private:
  const InverterKind inverter_kind_;
  std::unique_ptr<SlaterMatrixInverter<FULL_VALUE, VT>> device_inverter_;
};

template<BackendKind PL, typename VT, typename FULL_VALUE>
SlaterDeterminantBatched<PL, VT, FULL_VALUE>::SlaterDeterminantBatched(ORBITALSet& phi,
                                                               int first,
                                                               int last,
                                                               int delayed_update_depth,
                                                               InverterKind inverter_kind)
    : SlaterDeterminantBase("SlaterDeterminantBatched", phi, first, last),
      delay_rank_(delayed_update_depth),
      inverter_kind_(inverter_kind),
      DeviceToHostTimer(allocGlobalTimer("SlaterDeterminantBatched::D2H", timer_level_detailed)),
      HostToDeviceTimer(allocGlobalTimer("SlaterDeterminantBatched::H2D", timer_level_detailed))
{
  static_assert(std::is_same<ORBITALSet::ValueType, typename RowUpdaterSelector<PL, VT>::RowUpdater::NumScalar>::value);
  resize(ParticleCount, ParticleCount);

#ifndef MC_COMPLEX
  RotatedOrbitals* rotated_orbitals = dynamic_cast<RotatedOrbitals*>(&orbital_set_);
  if (rotated_orbitals)
    rotated_orbitals->defineOptParams(ParticleCount);
#endif
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
std::unique_ptr<SlaterDeterminantBase> SlaterDeterminantBatched<PL, VT, FULL_VALUE>::copyStateFrom(ORBITALSet& phi) const
{
  return std::make_unique<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(phi, StartSlot, EndSlot, delay_rank_,
                                                                 inverter_kind_);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::resize(int nel, int orbital_request)
{
  int orbital_total = orbital_request;
  if (orbital_total <= 0)
    orbital_total = nel;
  slaterInverse_.resize(orbital_total, paddedElemCount<NumScalar>(orbital_total));
  slaterMat_vdl.resize(nel * orbital_total);
  slaterMat_scratch.attachExternal(slaterMat_vdl, slaterMat_vdl.data(0), nel, orbital_total);
  slaterMat_host.attachExternal(slaterMat_vdl.data(0), nel, orbital_total);
  gradMat.attachExternal(reinterpret_cast<GradientVec*>(slaterMat_vdl.data(2)), nel, orbital_total);
  laplacianMat.attachExternal(slaterMat_vdl.data(1), nel, orbital_total);

  orbitalVec.resize(OrbitalTotal);
  orbitalVec_host_view.attachExternal(orbitalVec.data(), OrbitalTotal);
  gradVec.resize(OrbitalTotal);
  gradVec_host_view.attachExternal(gradVec.data(), OrbitalTotal);
  laplacianVec.resize(OrbitalTotal);
  laplacianVec_host_view.attachExternal(laplacianVec.data(), OrbitalTotal);
  spinDerivVec.resize(OrbitalTotal);
  spinDerivVec_host_view.attachExternal(spinDerivVec.data(), OrbitalTotal);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::resizeIonDerivScratch()
{
  grad_source_mat.resize(ParticleCount, OrbitalTotal);
  grad_laplacian_source_mat.resize(ParticleCount, OrbitalTotal);
  hess_source_mat.resize(ParticleCount, OrbitalTotal);
  orb_alpha_inv.resize(ParticleCount, OrbitalTotal);
  grad_orb_inv.resize(ParticleCount, OrbitalTotal);
  laplacian_orb_inv.resize(ParticleCount, OrbitalTotal);
  hess_orb_alpha_inv.resize(ParticleCount, OrbitalTotal);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::registerTrialWFFastDerivWrapper(const ParticleSystem& P,
                                                                        TrialWFDerivEvaluator& twf) const
{ twf.registerOrbitalGroup(P, P.getGroupIndex(StartSlot), &orbital_set_); }

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::registerResources(WorkspacePool& resource_bundle) const
{ resource_bundle.registerWorkspace(std::make_unique<SlaterDeterminantBatchedMultiWalkerResource>(inverter_kind_)); }

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::borrowResource(
    WorkspacePool& resource_bundle,
    const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head          = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  wfc_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<SlaterDeterminantBatchedMultiWalkerResource>();
  auto& batch_resource              = wfc_head.batch_scratch_handle_.fetchResource();
  batch_resource.det_row_updater.resize(component_ref_list.size(), OrbitalTotal, delay_rank_);
  batch_resource.slater_inverse_refs.reserve(component_ref_list.size());
  for (PsiPart& wfc : component_ref_list)
  {
    auto& det = static_cast<SlaterDeterminantBatched<PL, VT, FULL_VALUE>&>(wfc);
    batch_resource.slater_inverse_refs.push_back(det.slaterInverse_);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::returnResource(
    WorkspacePool& resource_bundle,
    const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& wfc_head = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  wfc_head.batch_scratch_handle_.fetchResource().slater_inverse_refs.clear();
  resource_bundle.returnWorkspace(wfc_head.batch_scratch_handle_);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::SlaterDeterminantBatchedMultiWalkerResource& SlaterDeterminantBatched<
    PL, VT, FULL_VALUE>::walker_resource(const RefListWithHead<PsiPart>& component_ref_list)
{
  auto& wfc_head = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  return wfc_head.batch_scratch_handle_.fetchResource();
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeInverse(const MirroredMatrix<NumScalar>& slaterMat, MirroredMatrix<NumScalar>& detInverse)
{
  ScopedWallTimer matrix_invert_timer(InvertTimer);
  cpu_inverter_.inverse_transposed(slaterMat, detInverse, log_amplitude_);
  detInverse.syncToDevice();

#ifndef NDEBUG
  auto& inverse_mat_ref = slaterInverse_;
  placeholder_mat.attachExternal(inverse_mat_ref.data(), inverse_mat_ref.rows(), inverse_mat_ref.cols());
#endif
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeInverse(const RefListWithHead<PsiPart>& component_ref_list,
                                                          const RefList<const MirroredMatrix<NumScalar>>& src_mat_list,
                                                          const RefList<MirroredMatrix<NumScalar>>& inverse_out_list)
{
  auto& wfc_head = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  auto& batch_resource     = wfc_head.batch_scratch_handle_.fetchResource();
  ScopedWallTimer matrix_invert_timer(wfc_head.InvertTimer);
  const auto nw = component_ref_list.size();
  auto& log_det_values = batch_resource.log_det_vec;

  log_det_values.resize(nw);

  batch_resource.get_device_inverter().batch_inverse_transposed(batch_resource.det_row_updater.queue, src_mat_list, inverse_out_list,
                                                   log_det_values);

  for (int iw = 0; iw < nw; ++iw)
  {
    auto& det      = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    det.log_amplitude_ = -log_det_values[iw];
#ifndef NDEBUG
    auto& inverse_mat_ref = det.slaterInverse_;
    det.placeholder_mat.attachExternal(inverse_mat_ref.data(), inverse_mat_ref.rows(), inverse_mat_ref.cols());
#endif
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::GradientVec SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeGradient(ParticleSystem& P,
                                                                                                     int iat)
{
  ScopedWallTimer timer_scope_guard(SingleRatioTimer);
  const int LocalRowIndex = iat - StartSlot;
  GradientVec g                 = simd::dot(slaterInverse_[LocalRowIndex], gradMat[LocalRowIndex], OrbitalTotal);
  return g;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
std::vector<const typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::NumScalar*> SlaterDeterminantBatched<PL, VT, FULL_VALUE>::
    device_grad_rows(int LocalRowIndex, const RefListWithHead<PsiPart>& component_ref_list) const
{
  std::vector<const NumScalar*> grad_rows(component_ref_list.size(), nullptr);
  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& det     = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    grad_rows[iw] = det.slaterMat_vdl.offload_pointer() + slaterMat_vdl.capacity() * 2 + OrbitalTotal * LocalRowIndex * DIM;
  }
  return grad_rows;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                                                        const RefListWithHead<ParticleSystem>& particle_sets,
                                                        int iat,
                                                        std::vector<GradientVec>& grad_current) const
{
  assert(this == &component_ref_list.getHead());
  auto& batch_resource = walker_resource(component_ref_list);
  ScopedWallTimer timer_scope_guard(SingleRatioTimer);

  const int LocalRowIndex                                  = iat - StartSlot;
  const std::vector<const NumScalar*> slater_grad_row_list = device_grad_rows(LocalRowIndex, component_ref_list);
  batch_resource.det_row_updater.batch_computeGradient(batch_resource.slater_inverse_refs, LocalRowIndex,
                            slater_grad_row_list, grad_current);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::GradientVec SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeGradientWithSpin(
    ParticleSystem& P,
    int iat,
    ComplexNum& spin_derivative)
{
  orbital_set_.evaluate_spin_derivative(P, iat, orbitalVec_host_view, spinDerivVec_host_view);
  ScopedWallTimer timer_scope_guard(SingleRatioTimer);
  const int LocalRowIndex = iat - StartSlot;
  GradientVec g                 = simd::dot(slaterInverse_[LocalRowIndex], gradMat[LocalRowIndex], OrbitalTotal);
  ComplexNum spin_grad_val     = simd::dot(slaterInverse_[LocalRowIndex], spinDerivVec.data(), OrbitalTotal);
  spin_derivative += spin_grad_val;
  return g;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::evaluate_spin_orbitals(const RefListWithHead<PsiPart>& component_ref_list,
                                                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                                                          int iat,
                                                                          StagedMatrix<ComplexNum>& spin_derivs) const
{
  RefListWithHead<ORBITALSet> base_orbital_list(orbital_set_);
  for (int iw = 0; iw < component_ref_list.size(); iw++)
    base_orbital_list.push_back(component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw).orbital_set_);

  RefList<ORBITALSet::OrbitalValues> value_vec_list, laplacian_vec_list;
  RefList<ORBITALSet::OrbitalGradients> orbital_gradient_refs;
  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    value_vec_list.push_back(det.orbitalVec_host_view);
    orbital_gradient_refs.push_back(det.gradVec_host_view);
    laplacian_vec_list.push_back(det.laplacianVec_host_view);
  }

  auto& phi_head = base_orbital_list.getHead();
  phi_head.batch_evaluateVdlWithSpin(base_orbital_list, particle_sets, iat, value_vec_list, orbital_gradient_refs, laplacian_vec_list, spin_derivs);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeGradientWithSpin(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<GradientVec>& grad_current,
    std::vector<ComplexNum>& spin_deriv_current) const
{
  assert(this == &component_ref_list.getHead());
  auto& batch_resource   = walker_resource(component_ref_list);
  auto& batch_spin_deriv = batch_resource.batch_spin_deriv;
  ScopedWallTimer timer_scope_guard(SingleRatioTimer);

  const int nw           = component_ref_list.size();
  const int orbitals_in_det = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>().orbital_set_.size();
  batch_spin_deriv.resize(nw, orbitals_in_det);

  evaluate_spin_orbitals(component_ref_list, particle_sets, iat, batch_spin_deriv);

  const int LocalRowIndex                                 = iat - StartSlot;
  const std::vector<const NumScalar*> slater_grad_row_list = device_grad_rows(LocalRowIndex, component_ref_list);

  batch_resource.det_row_updater.batch_computeGradientWithSpin(batch_resource.slater_inverse_refs, LocalRowIndex, slater_grad_row_list, batch_spin_deriv,
                                    grad_current, spin_deriv_current);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::WaveAmplitude SlaterDeterminantBatched<PL, VT, FULL_VALUE>::ratioAndGrad(
    ParticleSystem& P,
    int iat,
    GradientVec& single_move_gradient)
{
  ScopeMode = SINGLE_MOVE_PARTIAL;

  {
    ScopedWallTimer timer_scope_guard(OrbitalVDLTimer);
    orbital_set_.evaluateVdl(P, iat, orbitalVec_host_view, gradVec_host_view, laplacianVec_host_view);
  }

  {
    ScopedWallTimer timer_scope_guard(SingleRatioTimer);
    const int LocalRowIndex = iat - StartSlot;
    moveRatio               = simd::dot(slaterInverse_[LocalRowIndex], orbitalVec.data(), OrbitalTotal);
    single_move_gradient += static_cast<NumScalar>(static_cast<WaveAmplitude>(1.0) / moveRatio) *
        simd::dot(slaterInverse_[LocalRowIndex], gradVec.data(), OrbitalTotal);
  }
  return moveRatio;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
RefListWithHead<ORBITALSet> SlaterDeterminantBatched<PL, VT, FULL_VALUE>::orbital_set_refs(
    const RefListWithHead<PsiPart>& component_ref_list) const
{
  RefListWithHead<ORBITALSet> base_orbital_list(orbital_set_);
  base_orbital_list.reserve(component_ref_list.size());
  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    base_orbital_list.push_back(det.orbital_set_);
  }
  return base_orbital_list;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                                         int iat,
                                                         std::vector<WaveAmplitude>& ratio_values,
                                                         std::vector<GradientVec>& proposed_gradients) const
{
  assert(this == &component_ref_list.getHead());
  auto& wfc_head     = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  auto& batch_resource         = wfc_head.batch_scratch_handle_.fetchResource();
  auto& batch_vdl_arr      = batch_resource.batch_vdl_arr;
  auto& candidate_ratio_list   = batch_resource.candidate_ratio_list;
  auto& candidate_grad_list = batch_resource.candidate_grad_list;
  const auto nw = component_ref_list.size();
  {
    ScopedWallTimer timer_scope_guard(OrbitalVDLTimer);
    const auto base_orbital_list(orbital_set_refs(component_ref_list));
    const int LocalRowIndex = iat - StartSlot;

    auto inverseRow_dev_ptr_list =
        batch_resource.det_row_updater.batch_fetch_row(batch_resource.slater_inverse_refs,
                                   LocalRowIndex, !orbital_set_.supportsDeviceOffload());

    batch_vdl_arr.resize(ORBITALSet::DIM_VDL, nw, OrbitalTotal);
    candidate_ratio_list.resize(nw);
    candidate_grad_list.resize(nw);

    wfc_head.orbital_set_.batch_evaluateVDLandDetRatioGrads(base_orbital_list, particle_sets, iat, inverseRow_dev_ptr_list, batch_vdl_arr,
                                                   candidate_ratio_list, candidate_grad_list);
  }

  wfc_head.ScopeMode = SINGLE_MOVE_PARTIAL;
  for (int iw = 0; iw < nw; iw++)
  {
    auto& det      = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    det.ScopeMode = SINGLE_MOVE_PARTIAL;
    ratio_values[iw] = det.moveRatio = candidate_ratio_list[iw];
  }
  for (int iw = 0; iw < nw; iw++)
    proposed_gradients[iw] += candidate_grad_list[iw];
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_ratioAndGradWithSpin(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<WaveAmplitude>& ratio_values,
    std::vector<GradientVec>& proposed_gradients,
    std::vector<ComplexNum>& spin_deriv_new) const
{
  assert(this == &component_ref_list.getHead());
  auto& wfc_head         = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  auto& batch_resource             = wfc_head.batch_scratch_handle_.fetchResource();
  auto& batch_vdl_arr          = batch_resource.batch_vdl_arr;
  auto& candidate_ratio_list       = batch_resource.candidate_ratio_list;
  auto& candidate_grad_list     = batch_resource.candidate_grad_list;
  auto& candidate_spin_grad_list = batch_resource.candidate_spin_grad_list;
  const auto nw = component_ref_list.size();
  {
    ScopedWallTimer timer_scope_guard(OrbitalVDLTimer);
    const auto base_orbital_list(orbital_set_refs(component_ref_list));
    const int LocalRowIndex = iat - StartSlot;

    auto inverseRow_dev_ptr_list =
        batch_resource.det_row_updater.batch_fetch_row(batch_resource.slater_inverse_refs,
                                   LocalRowIndex, !orbital_set_.supportsDeviceOffload());

    batch_vdl_arr.resize(ORBITALSet::DIM_VDL, nw, OrbitalTotal);
    candidate_ratio_list.resize(nw);
    candidate_grad_list.resize(nw);
    candidate_spin_grad_list.resize(nw);

    wfc_head.orbital_set_.batch_evaluateVdlAndRatioGradsSpin(base_orbital_list, particle_sets, iat, inverseRow_dev_ptr_list, batch_vdl_arr,
                                                           candidate_ratio_list, candidate_grad_list, candidate_spin_grad_list);
  }

  for (int iw = 0; iw < nw; iw++)
  {
    proposed_gradients[iw] += candidate_grad_list[iw];
    spin_deriv_new[iw] += candidate_spin_grad_list[iw];
  }

  wfc_head.ScopeMode = SINGLE_MOVE_PARTIAL;
  for (int iw = 0; iw < nw; iw++)
  {
    auto& det      = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    det.ScopeMode = SINGLE_MOVE_PARTIAL;
    ratio_values[iw] = det.moveRatio = candidate_ratio_list[iw];
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::WaveAmplitude SlaterDeterminantBatched<PL, VT, FULL_VALUE>::ratioAndGradWithSpin(
    ParticleSystem& P,
    int iat,
    GradientVec& single_move_gradient,
    ComplexNum& spin_derivative_iat)
{
  ScopeMode = SINGLE_MOVE_PARTIAL;

  {
    ScopedWallTimer timer_scope_guard(OrbitalVDLTimer);
    orbital_set_.evaluateVDL_spin(P, iat, orbitalVec_host_view, gradVec_host_view, laplacianVec_host_view, spinDerivVec_host_view);
  }

  {
    ScopedWallTimer timer_scope_guard(SingleRatioTimer);
    const int LocalRowIndex = iat - StartSlot;
    moveRatio               = simd::dot(slaterInverse_[LocalRowIndex], orbitalVec.data(), OrbitalTotal);
    single_move_gradient += static_cast<NumScalar>(static_cast<WaveAmplitude>(1.0) / moveRatio) *
        simd::dot(slaterInverse_[LocalRowIndex], gradVec.data(), OrbitalTotal);
    spin_derivative_iat += static_cast<NumScalar>(static_cast<WaveAmplitude>(1.0) / moveRatio) *
        simd::dot(slaterInverse_[LocalRowIndex], spinDerivVec.data(), OrbitalTotal);
  }
  return moveRatio;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeGradLap(ParticleSystem::ParticleDerivVec& G,
                                                      ParticleSystem::ParticleSecondDeriv& L) const
{
  for (size_t i = 0, iat = StartSlot; i < ParticleCount; ++i, ++iat)
  {
    GradientVec rv   = simd::dot(slaterInverse_[i], gradMat[i], OrbitalTotal);
    NumScalar lap = simd::dot(slaterInverse_[i], laplacianMat[i], OrbitalTotal);
    G[iat] += rv;
    L[iat] += lap - dot(rv, rv);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::LogPsiValue SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeLogGradLap(
    const ParticleSystem& P,
    ParticleSystem::ParticleDerivVec& G,
    ParticleSystem::ParticleSecondDeriv& L,
    bool fullrecompute)
{
  if (fullrecompute)
    computeLogValue(P, G, L);
  else
  {
    if (ScopeMode == SINGLE_MOVE_RATIO)
    {
      ScopedWallTimer orbital_eval_timer(OrbitalVDLTimer);
      orbital_set_.evaluate_by_particle(P, StartSlot, EndSlot, slaterMat_host, gradMat, laplacianMat);
    }
    ScopeMode = WHOLE_WALKER;
    computeGradLap(G, L);
  }
  return log_amplitude_;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                                          const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                                                          const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                                                          bool fullrecompute) const
{
  assert(this == &component_ref_list.getHead());
  auto& wfc_head = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  if (fullrecompute)
    batch_computeLogValue(component_ref_list, particle_sets, grad_list, lap_list);
  else
  {
    const auto nw = component_ref_list.size();

    if (ScopeMode == SINGLE_MOVE_RATIO)
    {
      ScopedWallTimer orbital_eval_timer(OrbitalVDLTimer);

      RefListWithHead<ORBITALSet> base_orbital_list(orbital_set_);
      RefList<Table2D<NumScalar>> slaterMat_scratch_list;
      RefList<Table2D<GradientVec>> gradMat_list;
      RefList<Table2D<NumScalar>> laplacianMat_list;
      base_orbital_list.reserve(component_ref_list.size());
      slaterMat_scratch_list.reserve(nw);
      gradMat_list.reserve(nw);
      laplacianMat_list.reserve(nw);

      for (int iw = 0; iw < nw; iw++)
      {
        auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
        base_orbital_list.push_back(det.orbital_set_);
        slaterMat_scratch_list.push_back(det.slaterMat_host);
        gradMat_list.push_back(det.gradMat);
        laplacianMat_list.push_back(det.laplacianMat);
      }

      orbital_set_.batch_evaluate_untransposed(base_orbital_list, particle_sets, StartSlot, EndSlot, slaterMat_scratch_list, gradMat_list, laplacianMat_list);
    }

    for (int iw = 0; iw < nw; iw++)
    {
      auto& det      = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
      det.ScopeMode = WHOLE_WALKER;
      det.computeGradLap(grad_list[iw], lap_list[iw]);
    }
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::WaveAmplitude SlaterDeterminantBatched<PL, VT, FULL_VALUE>::ratio(ParticleSystem& P,
                                                                                                      int iat)
{
  ScopeMode             = SINGLE_MOVE_RATIO;
  const int LocalRowIndex = iat - StartSlot;
  {
    ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
    orbital_set_.evaluateValuesOnly(P, iat, orbitalVec_host_view);
  }
  {
    ScopedWallTimer timer_scope_guard(SingleRatioTimer);
    moveRatio = simd::dot(slaterInverse_[LocalRowIndex], orbitalVec.data(), OrbitalTotal);
  }
  return moveRatio;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                                         int iat,
                                                         std::vector<WaveAmplitude>& ratio_values) const
{
  assert(this == &component_ref_list.getHead());
  auto& wfc_head     = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  auto& batch_resource         = wfc_head.batch_scratch_handle_.fetchResource();
  auto& batch_vdl_arr      = batch_resource.batch_vdl_arr;
  auto& candidate_ratio_list   = batch_resource.candidate_ratio_list;
  auto& candidate_grad_list = batch_resource.candidate_grad_list;
  const int nw               = component_ref_list.size();

  {
    ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
    RefListWithHead<ORBITALSet> base_orbital_list(orbital_set_);
    base_orbital_list.reserve(nw);

    const int LocalRowIndex = iat - StartSlot;
    for (int iw = 0; iw < nw; iw++)
    {
      auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
      base_orbital_list.push_back(det.orbital_set_);
    }

    auto inverseRow_dev_ptr_list =
        batch_resource.det_row_updater.batch_fetch_row(batch_resource.slater_inverse_refs,
                                   LocalRowIndex, !orbital_set_.supportsDeviceOffload());

    batch_vdl_arr.resize(ORBITALSet::DIM_VDL, nw, OrbitalTotal);
    candidate_ratio_list.resize(nw);
    candidate_grad_list.resize(nw);

    wfc_head.orbital_set_.batch_evaluateVDLandDetRatioGrads(base_orbital_list, particle_sets, iat, inverseRow_dev_ptr_list, batch_vdl_arr,
                                                   candidate_ratio_list, candidate_grad_list);
  }

  wfc_head.ScopeMode = SINGLE_MOVE_RATIO;
  store_move_ratios(component_ref_list, candidate_ratio_list, ratio_values);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::store_move_ratios(const RefListWithHead<PsiPart>& component_ref_list,
                                                                     const std::vector<NumScalar>& candidate_ratios,
                                                                     std::vector<WaveAmplitude>& ratio_values)
{
  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& det      = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    det.ScopeMode = SINGLE_MOVE_RATIO;
    ratio_values[iw] = det.moveRatio = candidate_ratios[iw];
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeRatios(const ProbeParticleSet& VP, std::vector<NumScalar>& ratio_values)
{
  ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
  Vector<ValueType> inverse_row_view(slaterInverse_[VP.refParticleIndex - StartSlot], orbitalVec.size());
  orbital_set_.computeDetRatios(VP, orbitalVec_host_view, inverse_row_view, ratio_values);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeSpinorRatios(
    const ProbeParticleSet& VP,
    const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
    std::vector<NumScalar>& ratio_values)
{
  ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
  Vector<ValueType> inverse_row_view(slaterInverse_[VP.refParticleIndex - StartSlot], orbitalVec.size());
  orbital_set_.evaluateDetSpinMixedRatios(VP, orbitalVec_host_view, spin_mult_pair, inverse_row_view, ratio_values);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeRatios(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    std::vector<std::vector<NumScalar>>& ratio_values) const
{
  assert(this == &component_ref_list.getHead());
  const size_t nw = component_ref_list.size();

  RefListWithHead<ORBITALSet> base_orbital_list(orbital_set_);
  RefList<Vector<NumScalar>> orbitalVec_list;
  std::vector<const NumScalar*> inverseRowPtrs;
  base_orbital_list.reserve(nw);
  orbitalVec_list.reserve(nw);
  inverseRowPtrs.reserve(nw);

  {
    ScopedWallTimer timer_scope_guard(SingleRatioTimer);
    for (size_t iw = 0; iw < nw; iw++)
    {
      auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
      const ProbeParticleSet& vp(vp_group[iw]);
      const int LocalRowIndex = vp.refParticleIndex - StartSlot;
      base_orbital_list.push_back(det.orbital_set_);
      orbitalVec_list.push_back(det.orbitalVec_host_view);
      if (orbital_set_.supportsDeviceOffload())
        inverseRowPtrs.push_back(det.slaterInverse_.offload_pointer() + LocalRowIndex * slaterInverse_.cols());
      else
        inverseRowPtrs.push_back(det.slaterInverse_[LocalRowIndex]);
    }
  }

  {
    ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
    orbital_set_.batch_computeDetRatios(base_orbital_list, vp_group, orbitalVec_list, inverseRowPtrs, ratio_values);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeSpinorRatios(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
    std::vector<std::vector<NumScalar>>& ratio_values) const
{
  assert(this == &component_ref_list.getHead());
  const size_t nw = component_ref_list.size();

  RefListWithHead<ORBITALSet> base_orbital_list(orbital_set_);
  RefList<Vector<NumScalar>> orbitalVec_list;
  std::vector<const NumScalar*> inverseRowPtrs;
  base_orbital_list.reserve(nw);
  orbitalVec_list.reserve(nw);
  inverseRowPtrs.reserve(nw);

  {
    ScopedWallTimer timer_scope_guard(SingleRatioTimer);
    for (size_t iw = 0; iw < nw; iw++)
    {
      auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
      const ProbeParticleSet& vp(vp_group[iw]);
      const int LocalRowIndex = vp.refParticleIndex - StartSlot;
      base_orbital_list.push_back(det.orbital_set_);
      orbitalVec_list.push_back(det.orbitalVec_host_view);
      if (orbital_set_.supportsDeviceOffload())
        inverseRowPtrs.push_back(det.slaterInverse_.offload_pointer() + LocalRowIndex * slaterInverse_.cols());
      else
        inverseRowPtrs.push_back(det.slaterInverse_[LocalRowIndex]);
    }
  }

  {
    ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
    orbital_set_.batch_evaluateDetSpinMixedRatios(base_orbital_list, vp_group, orbitalVec_list, spin_factor_pair_list, inverseRowPtrs, ratio_values);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeRatiosAllToOne(ParticleSystem& P, std::vector<NumScalar>& ratio_values)
{
  {
    ScopedWallTimer timer_scope_guard(OrbitalValueTimer);
    orbital_set_.evaluateValuesOnly(P, -1, orbitalVec_host_view);
  }
  for (int i = 0; i < slaterInverse_.rows(); i++)
    ratio_values[StartSlot + i] = simd::dot(slaterInverse_[i], orbitalVec.data(), OrbitalTotal);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::LogPsiValue SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeLogValue(
    const ParticleSystem& P,
    ParticleSystem::ParticleDerivVec& G,
    ParticleSystem::ParticleSecondDeriv& L)
{
  rebuild_state(P);
  computeGradLap(G, L);
  return log_amplitude_;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_computeLogValue(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
    const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const
{
  assert(this == &component_ref_list.getHead());
  const std::vector<bool> recompute_flags(component_ref_list.size(), true);
  batch_rebuildState(component_ref_list, particle_sets, recompute_flags);

  for (int iw = 0; iw < component_ref_list.size(); iw++)
  {
    auto& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    det.computeGradLap(grad_list[iw], lap_list[iw]);
  }
}

static void require_blas_ok(const int status, const std::string& routine)
{
  if (status != 0)
    throw std::runtime_error("offloadBLAS::" + routine + " failed.");
}

template<typename T>
static void require_nonzero_ratio(const T& ratio, const char* what)
{
  if (ratio == T(0))
  {
    std::ostringstream msg;
    msg << "SlaterDeterminantBatched::" << what << " is " << ratio << "! Report a bug." << std::endl;
    throw std::runtime_error(msg.str());
  }
}

template<typename T>
static void copy_inverse_row(T* inverse_mat_ptr,
                             const int lda,
                             const int changedRow,
                             const int orbital_total,
                             T* row_copy_ptr,
                             T* scratch_ptr,
                             const T diag_shift)
{
  const int row_offset = changedRow * lda;
  #pragma omp target parallel for simd is_device_ptr(inverse_mat_ptr, scratch_ptr, row_copy_ptr)
  for (int i = 0; i < orbital_total; i++)
  {
    row_copy_ptr[i] = inverse_mat_ptr[row_offset + i];
    if (i == 0)
      scratch_ptr[changedRow] -= diag_shift;
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::applyRowUpdate(int changedRow)
{
  constexpr NumScalar cunit(1), cnil(0);
  const int orbital_total = slaterInverse_.rows();
  const int lda  = slaterInverse_.cols();
  scratch_.resize(orbital_total);
  row_copy_.resize(orbital_total);
  int placeholder_handle      = 0;
  const NumScalar* orbitalVec_ptr = orbitalVec.data();
  NumScalar* inverse_mat_ptr       = slaterInverse_.data();
  NumScalar* scratch_ptr       = scratch_.data();
  NumScalar* row_copy_ptr      = row_copy_.data();
  const NumScalar rank1_scale  = static_cast<NumScalar>(WaveAmplitude(-1) / moveRatio);
  #pragma omp target data map(always, tofrom: inverse_mat_ptr[:slaterInverse_.size()]) \
      use_device_ptr(orbitalVec_ptr, inverse_mat_ptr, scratch_ptr, row_copy_ptr)
  {
    require_blas_ok(offloadBLAS::mat_vec_mul(placeholder_handle, 'T', orbital_total, orbital_total, cunit, inverse_mat_ptr, lda, orbitalVec_ptr, 1, cnil,
                                             scratch_ptr, 1),
                    "mat_vec_mul");

    copy_inverse_row(inverse_mat_ptr, lda, changedRow, orbital_total, row_copy_ptr, scratch_ptr, cunit);

    require_blas_ok(offloadBLAS::ger(placeholder_handle, orbital_total, orbital_total, rank1_scale, row_copy_ptr, 1, scratch_ptr, 1, inverse_mat_ptr,
                                     lda),
                    "ger");
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  require_nonzero_ratio(moveRatio, "commitMove moveRatio");
  const int LocalRowIndex = iat - StartSlot;
  log_amplitude_ += valueToLogPsi(moveRatio);
  {
    ScopedWallTimer timer_scope_guard(MatUpdateTimer);
    orbitalVec.syncToDevice();
    applyRowUpdate(LocalRowIndex);
    if (ScopeMode == SINGLE_MOVE_PARTIAL && OrbitalTotal > 0)
    {
      simd::copy(gradMat[LocalRowIndex], gradVec.data(), OrbitalTotal);
      simd::copy(laplacianMat[LocalRowIndex], laplacianVec.data(), OrbitalTotal);
    }
  }
  moveRatio = 1.0;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_commitOrRevertMove(
    const RefListWithHead<PsiPart>& component_ref_list,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    const std::vector<bool>& accepted_flags,
    bool allow_delayed_update) const
{
  assert(this == &component_ref_list.getHead());
  auto& wfc_head   = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  auto& batch_resource       = wfc_head.batch_scratch_handle_.fetchResource();
  auto& batch_vdl_arr    = batch_resource.batch_vdl_arr;
  auto& candidate_ratio_list = batch_resource.candidate_ratio_list;

  ScopedWallTimer update(MatUpdateTimer);

  const int nw             = component_ref_list.size();
  const int accepted_tally = std::count(accepted_flags.begin(), accepted_flags.begin() + nw, true);

  std::vector<NumScalar*> slaterMat_grad_dev_ptr_list(accepted_tally, nullptr);
  std::vector<NumScalar*> slaterMat_laplacian_dev_ptr_list(accepted_tally, nullptr);

  const int LocalRowIndex = iat - StartSlot;
  for (int iw = 0, count = 0; iw < nw; iw++)
  {
    SlaterDeterminantBatched<PL, VT, FULL_VALUE>& det = component_ref_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    if (accepted_flags[iw])
    {
      slaterMat_grad_dev_ptr_list[count] = det.slaterMat_vdl.offload_pointer() + slaterMat_vdl.capacity() * 2 + OrbitalTotal * LocalRowIndex * DIM;
      slaterMat_laplacian_dev_ptr_list[count] = det.slaterMat_vdl.offload_pointer() + slaterMat_vdl.capacity() + OrbitalTotal * LocalRowIndex;
      require_nonzero_ratio(det.moveRatio, "batch_commitOrRevertMove det.moveRatio");
      det.log_amplitude_ += valueToLogPsi(det.moveRatio);
      count++;
    }
    det.moveRatio = 1.0;
  }

  batch_resource.det_row_updater.batch_commit_row(batch_resource.slater_inverse_refs, LocalRowIndex, slaterMat_grad_dev_ptr_list, slaterMat_laplacian_dev_ptr_list,
                                    accepted_flags, batch_vdl_arr, candidate_ratio_list);

  if (!allow_delayed_update)
    batch_resource.det_row_updater.batch_update_inv_mat(batch_resource.slater_inverse_refs);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::revertMove(int iat)
{ moveRatio = 1.0; }

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::finishUpdates()
{
  ScopedWallTimer update(MatUpdateTimer);
  if (ScopeMode == SINGLE_MOVE_PARTIAL)
  {
    auto* slaterMat_vdl_ptr = slaterMat_vdl.data();
    #pragma omp target update to(slaterMat_vdl_ptr[slaterMat_vdl.capacity():slaterMat_vdl.capacity()*4])
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_finishUpdates(
    const RefListWithHead<PsiPart>& component_ref_list) const
{
  assert(this == &component_ref_list.getHead());
  auto& batch_resource = walker_resource(component_ref_list);

  {
    ScopedWallTimer update(MatUpdateTimer);
    batch_resource.det_row_updater.batch_update_inv_mat(batch_resource.slater_inverse_refs);
  }

  {
    ScopedWallTimer d2h(DeviceToHostTimer);

    batch_resource.det_row_updater.batch_transfer_inv_D2H(batch_resource.slater_inverse_refs);

    if (ScopeMode == SINGLE_MOVE_PARTIAL)
      stage_vdl_to_host(component_ref_list);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::stage_vdl_to_host(const RefListWithHead<PsiPart>& component_ref_list) const
{
  auto& queue = walker_resource(component_ref_list).det_row_updater.queue;
  for (PsiPart& wfc : component_ref_list)
  {
    auto& vdl           = static_cast<SlaterDeterminantBatched<PL, VT, FULL_VALUE>&>(wfc).slaterMat_vdl;
    const size_t stride = vdl.capacity();
    queue.stageToHost(vdl, stride * 4, stride);
  }
  queue.sync();
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::rebuild_state(const ParticleSystem& P)
{
  {
    ScopedWallTimer orbital_eval_timer(OrbitalVDLTimer);

    ScopeMode = WHOLE_WALKER;
    orbital_set_.evaluate_by_particle(P, StartSlot, EndSlot, slaterMat_host, gradMat, laplacianMat);
    auto* slaterMat_vdl_ptr = slaterMat_vdl.data();
    #pragma omp target update to(slaterMat_vdl_ptr[slaterMat_vdl.capacity():slaterMat_vdl.capacity()*4])
  }
  computeInverse(slaterMat_scratch, slaterInverse_);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                                         const std::vector<bool>& rebuild_state) const
{
  auto& wfc_head = component_ref_list.getDowncastHead<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>();
  const auto nw    = component_ref_list.size();

  RefListWithHead<PsiPart> subset_wfc_list(component_ref_list.getHead());
  RefListWithHead<ParticleSystem> subset_p_list(particle_sets.getHead());
  RefListWithHead<ORBITALSet> base_orbital_list(wfc_head.orbital_set_);
  std::vector<Table2D<NumScalar>> slaterMat_host_views;
  RefList<const MirroredMatrix<NumScalar>> slaterMat_scratch_list;
  RefList<Table2D<NumScalar>> slaterMat_host_list;
  RefList<Table2D<GradientVec>> gradMat_list;
  RefList<Table2D<NumScalar>> laplacianMat_list;
  RefList<MirroredMatrix<NumScalar>> slaterInverse_list;

  subset_wfc_list.reserve(nw);
  subset_p_list.reserve(nw);
  base_orbital_list.reserve(nw);
  slaterMat_host_views.reserve(nw);
  slaterMat_scratch_list.reserve(nw);
  gradMat_list.reserve(nw);
  laplacianMat_list.reserve(nw);
  slaterInverse_list.reserve(nw);

  for (int iw = 0; iw < nw; iw++)
    if (rebuild_state[iw])
    {
      subset_wfc_list.push_back(component_ref_list[iw]);
      subset_p_list.push_back(particle_sets[iw]);
    }

  if (!subset_wfc_list.size())
    return;

  for (int iw = 0; iw < subset_wfc_list.size(); iw++)
  {
    auto& det = subset_wfc_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    base_orbital_list.push_back(det.orbital_set_);
    slaterMat_scratch_list.push_back(det.slaterMat_scratch);
    slaterMat_host_list.push_back(det.slaterMat_host);
    gradMat_list.push_back(det.gradMat);
    laplacianMat_list.push_back(det.laplacianMat);
    slaterInverse_list.push_back(det.slaterInverse_);
  }

  {
    ScopedWallTimer orbital_eval_timer(wfc_head.OrbitalVDLTimer);
    wfc_head.orbital_set_.batch_evaluate_untransposed(base_orbital_list, subset_p_list, wfc_head.StartSlot, wfc_head.EndSlot,
                                            slaterMat_host_list, gradMat_list, laplacianMat_list);
  }

  batch_computeInverse(subset_wfc_list, slaterMat_scratch_list, slaterInverse_list);

  {
    ScopedWallTimer d2h(HostToDeviceTimer);
    stage_vdl_to_device(subset_wfc_list);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::stage_vdl_to_device(const RefListWithHead<PsiPart>& subset_wfc_list)
{
  RefList<MirroredVDLVector> slaterMat_vdl_list;
  slaterMat_vdl_list.reserve(subset_wfc_list.size());
  for (int iw = 0; iw < subset_wfc_list.size(); iw++)
  {
    auto& det = subset_wfc_list.getDowncastElement<SlaterDeterminantBatched<PL, VT, FULL_VALUE>>(iw);
    slaterMat_vdl_list.push_back(det.slaterMat_vdl);
    det.ScopeMode = WHOLE_WALKER;
  }

  auto& queue = walker_resource(subset_wfc_list).det_row_updater.queue;
  for (MirroredVDLVector& slaterMat_vdl : slaterMat_vdl_list)
  {
    const size_t stride = slaterMat_vdl.capacity();
    queue.stageToDevice(slaterMat_vdl, stride * 4, stride);
  }
  queue.sync();
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  buf.add(slaterInverse_.head_ptr(), slaterInverse_.tail_ptr());
  buf.add(gradMat.head_ptr(), gradMat.tail_ptr());
  buf.add(laplacianMat.head_ptr(), laplacianMat.tail_ptr());
  buf.add(log_amplitude_);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::LogPsiValue SlaterDeterminantBatched<PL, VT, FULL_VALUE>::packToBuffer(
    ParticleSystem& P,
    StateBufferType& buf,
    bool fullrecompute)
{
  computeLogGradLap(P, P.G, P.L, fullrecompute);
  ScopedWallTimer timer_scope_guard(PackTimer);
  buf.put(slaterInverse_.head_ptr(), slaterInverse_.tail_ptr());
  buf.put(gradMat.head_ptr(), gradMat.tail_ptr());
  buf.put(laplacianMat.head_ptr(), laplacianMat.tail_ptr());
  buf.put(log_amplitude_);
  return log_amplitude_;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  ScopedWallTimer timer_scope_guard(PackTimer);
  buf.get(slaterInverse_.head_ptr(), slaterInverse_.tail_ptr());
  buf.get(gradMat.head_ptr(), gradMat.tail_ptr());
  buf.get(laplacianMat.head_ptr(), laplacianMat.tail_ptr());
  slaterInverse_.syncToDevice();
  auto* slaterMat_vdl_ptr           = slaterMat_vdl.data();
  const size_t slaterMat_vdl_stride = slaterMat_vdl.capacity();
  #pragma omp target update to(slaterMat_vdl_ptr[slaterMat_vdl_stride:slaterMat_vdl_stride*4])
  buf.get(log_amplitude_);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                                                        const TunableParamSet& optimizable_params,
                                                                        const std::vector<ValueType>& weight_values,
                                                                        const std::vector<ValueType>& coeff_ratio_vals,
                                                                        Vector<ValueType>& param_deriv_local_op)
{
  assert(VP.refParticleIndex - StartSlot >= 0);
  orbital_set_.computeWeightedDerivRatios(VP, optimizable_params, weight_values, coeff_ratio_vals, param_deriv_local_op, StartSlot, EndSlot);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeWeightedSpinorDerivRatios(
    const ProbeParticleSet& VP,
    const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
    const TunableParamSet& optimizable_params,
    const std::vector<ValueType>& weight_values,
    const std::vector<ValueType>& coeff_ratio_vals,
    Vector<ValueType>& param_deriv_local_op)
{
  const int LocalRowIndex = VP.refParticleIndex - StartSlot;
  assert(LocalRowIndex >= 0);
  std::copy_n(slaterInverse_[LocalRowIndex], laplacianVec.size(), laplacianVec.data());
  orbital_set_.computeWeightedSpinorDerivRatios(VP, spin_mult_pair, optimizable_params, orbitalVec_host_view, laplacianVec_host_view, weight_values,
                                         coeff_ratio_vals, param_deriv_local_op, StartSlot, EndSlot);
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::GradientVec SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeSourceGradient(
    ParticleSystem& P,
    ParticleSystem& emitter,
    int iat)
{
  GradientVec g(0.0);
  if (orbital_set_.supportsIonDerivs())
  {
    resizeIonDerivScratch();
    orbital_set_.evaluateSourceDerivatives(P, StartSlot, EndSlot, emitter, iat, grad_source_mat);
    for (int i = 0; i < slaterInverse_.rows(); i++)
      g += simd::dot(slaterInverse_[i], grad_source_mat[i], OrbitalTotal);
  }

  return g;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out)
{
  hess_source_mat.resize(slaterInverse_.rows(), OrbitalTotal);
  Table2D<NumScalar> slaterMat_scratch_host(slaterMat_scratch.data(), slaterMat_scratch.rows(), slaterMat_scratch.cols());
  orbital_set_.evaluate_by_particle(P, StartSlot, EndSlot, slaterMat_scratch_host, gradMat, hess_source_mat);
  computeInverse(slaterMat_scratch, slaterInverse_);

  orb_alpha_inv      = 0.0;
  grad_orb_inv       = 0.0;
  laplacian_orb_inv       = 0.0;
  hess_orb_alpha_inv = 0.0;

  for (int i = 0, iat = StartSlot; i < ParticleCount; i++, iat++)
  {
    GradientVec rv = simd::dot(slaterInverse_[i], gradMat[i], OrbitalTotal);
    SecondDeriv hess_scratch;
    hess_scratch           = 0.0;
    hess_scratch           = simd::dot(slaterInverse_[i], hess_source_mat[i], OrbitalTotal);
    hessians_out[iat] = hess_scratch - dyadicProduct(rv, rv);
  }
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
typename SlaterDeterminantBatched<PL, VT, FULL_VALUE>::GradientVec SlaterDeterminantBatched<PL, VT, FULL_VALUE>::computeSourceGradient(
    ParticleSystem& P,
    ParticleSystem& emitter,
    int iat,
    FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
    FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim)
{
  GradientVec wfGradient(0.0);
  if (orbital_set_.supportsIonDerivs())
  {
    resizeIonDerivScratch();
    orbital_set_.evaluateSourceDerivatives(P, StartSlot, EndSlot, emitter, iat, grad_source_mat, hess_source_mat,
                            grad_laplacian_source_mat);

    orb_alpha_inv      = 0.0;
    grad_orb_inv       = 0.0;
    laplacian_orb_inv       = 0.0;
    hess_orb_alpha_inv = 0.0;
    for (int i = 0; i < ParticleCount; i++)
      for (int j = 0; j < OrbitalTotal; j++)
      {
        laplacian_orb_inv(i, j) = 0.0;
        for (int k = 0; k < OrbitalTotal; k++)
          laplacian_orb_inv(i, j) += laplacianMat(i, k) * slaterInverse_(j, k);
      }
    for (int dim = 0; dim < CORE_DIM; dim++)
    {
      for (int i = 0; i < ParticleCount; i++)
        for (int j = 0; j < OrbitalTotal; j++)
        {
          for (int k = 0; k < OrbitalTotal; k++)
          {
            orb_alpha_inv(i, j)[dim] += grad_source_mat(i, k)[dim] * slaterInverse_(j, k);
            grad_orb_inv(i, j)[dim] += gradMat(i, k)[dim] * slaterInverse_(j, k);
            for (int spatial_component = 0; spatial_component < CORE_DIM; spatial_component++)
              hess_orb_alpha_inv(i, j)(dim, spatial_component) += hess_source_mat(i, k)(dim, spatial_component) * slaterInverse_(j, k);
          }
        }
    }
    for (int i = 0, iel = StartSlot; i < ParticleCount; i++, iel++)
    {
      SecondDeriv deriv_value(0.0);
      GradientVec grad_laplacian_val(0.0);
      for (int dim = 0; dim < CORE_DIM; dim++)
        for (int spatial_component = 0; spatial_component < CORE_DIM; spatial_component++)
          deriv_value(dim, spatial_component) = hess_orb_alpha_inv(i, i)(dim, spatial_component);
      for (int j = 0; j < OrbitalTotal; j++)
      {
        wfGradient += grad_source_mat(i, j) * slaterInverse_(i, j);
        for (int dim = 0; dim < CORE_DIM; dim++)
          for (int k = 0; k < CORE_DIM; k++)
            deriv_value(dim, k) -= orb_alpha_inv(j, i)[dim] * grad_orb_inv(i, j)[k];
      }
      for (int dim = 0; dim < CORE_DIM; dim++)
      {
        for (int k = 0; k < CORE_DIM; k++)
          second_grads[dim][iel][k] += deriv_value(dim, k);
        for (int j = 0; j < OrbitalTotal; j++)
        {
          lapl_per_dim[dim][iel] += grad_laplacian_source_mat(i, j)[dim] * slaterInverse_(i, j);
          if (j == i)
            for (int spatial_component = 0; spatial_component < CORE_DIM; spatial_component++)
              lapl_per_dim[dim][iel] -= (WorkFloat)2.0 * hess_orb_alpha_inv(j, i)(dim, spatial_component) * grad_orb_inv(i, j)[spatial_component];
          lapl_per_dim[dim][iel] -= orb_alpha_inv(j, i)[dim] * laplacian_orb_inv(i, j);
          for (int spatial_component = 0; spatial_component < CORE_DIM; spatial_component++)
            lapl_per_dim[dim][iel] +=
                (WorkFloat)2.0 * orb_alpha_inv(j, i)[dim] * grad_orb_inv(i, i)[spatial_component] * grad_orb_inv(i, j)[spatial_component];
        }
      }
    }
  }
  return wfGradient;
}

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::collectOptimizerDerivs(ParticleSystem& P,
                                                                const TunableParamSet& active,
                                                                Vector<NumScalar>& logpsi_param_derivs,
                                                                Vector<NumScalar>& param_deriv_local_op)
{ orbital_set_.collectOptimizerDerivs(P, active, logpsi_param_derivs, param_deriv_local_op, StartSlot, EndSlot); }

template<BackendKind PL, typename VT, typename FULL_VALUE>
void SlaterDeterminantBatched<PL, VT, FULL_VALUE>::collectOptimizerDerivsWF(ParticleSystem& P,
                                                                  const TunableParamSet& active,
                                                                  Vector<ValueType>& logpsi_param_derivs)
{ orbital_set_.collectOptimizerDerivsWF(P, active, logpsi_param_derivs, StartSlot, EndSlot); }

template class SlaterDeterminantBatched<BackendKind::OPENMP_OFFLOAD, MCTraits::ValueType, MCTraits::FullTypes::ValueType>;
template class SlaterDeterminantBatched<BackendKind::CUDA, MCTraits::ValueType, MCTraits::FullTypes::ValueType>;

}
