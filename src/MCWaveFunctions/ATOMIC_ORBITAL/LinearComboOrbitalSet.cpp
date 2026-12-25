

#include <algorithm>
#include "LinearComboOrbitalSet.h"
#include "MathKernels/DenseMatOps.h"
#include "CPU/BLAS.hpp"
#include "OmpDevice/offloadBLAS.hpp"
#include "OmpDevice/offloadReductionComplex.hpp"
#include <WorkspacePool.h>
#include <DeviceLinalg.hpp>

namespace simlib
{

struct LinearComboOrbitalSet::OrbitalBatchResource : public ReusableObject
{
  template<typename DT>
  using DeviceVector = Vector<DT, PageLockedMappedAllocator<DT>>;

  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<OrbitalBatchResource>(*this); }
  OrbitalBatchResource() : ReusableObject("LinearComboOrbitalSet"), linalg_handle(queue) {}
  OrbitalBatchResource(const OrbitalBatchResource&) : OrbitalBatchResource() {}

  OffloadBatchVDLArray batch_vdl_arr;
  OffloadBatchVDLArray basis_vdl_batch;
  OffloadBatchVArray phi_v;
  OffloadBatchVArray basis_v_batch;
  OffloadBatchVArray vp_phi_vals;
  OffloadBatchVArray vp_basis_v_batch;
  DeviceVector<const ValueType*> invRow_dev_list;
  StagedMatrix<ValueType> ratio_grad_buf;
  DeviceVector<size_t> vp_index_list;

  accel_ops::ExecStream<BackendKind::CUDA> queue;
  accel_ops::LinAlgHandle<BackendKind::CUDA> linalg_handle;
};

LinearComboOrbitalSet::LinearComboOrbitalSet(const std::string& buffer_label,
                             std::unique_ptr<localized_set_type>&& bs,
                             size_t orbitals_in_set,
                             bool identity,
                             bool offload_enabled)
    : ORBITALSet(buffer_label, orbitals_in_set),
      AoBasisSize(bs ? bs->getBasisCount() : 0),
      BasisIsOrbitals(identity),
      offloadEnabled_(offload_enabled),
      basis_eval_timer_(allocGlobalTimer("LinearComboOrbitalSet::BreakupRef", timer_level_detailed)),
      combine_timer_(allocGlobalTimer("LinearComboOrbitalSet::MO", timer_level_detailed))
{
  if (!bs)
    throw std::runtime_error("LinearComboOrbitalSet cannot take nullptr as its  basis set!");
  basisPtr = std::move(bs);
  WorkBuf.resize(AoBasisSize);
  WorkBasVdh.resize(AoBasisSize);
  WorkBasVdhdh.resize(AoBasisSize);
  if (!BasisIsOrbitals)
  {
    WorkOrbVdl.resize(OrbitalSetExtent);
    WorkOrbVdh.resize(OrbitalSetExtent);
    WorkOrbVdhdh.resize(OrbitalSetExtent);
    C = std::make_shared<DeviceValueMatrix>(OrbitalSetExtent, AoBasisSize);
  }
  LinearComboOrbitalSet::validateState();
}

LinearComboOrbitalSet::LinearComboOrbitalSet(const LinearComboOrbitalSet& in)
    : ORBITALSet(in),
      basisPtr(in.basisPtr->makeReplica()),
      C(in.C),
      AoBasisSize(in.AoBasisSize),
      Coef_backup(in.Coef_backup),
      BasisIsOrbitals(in.BasisIsOrbitals),
      offloadEnabled_(in.offloadEnabled_),
      basis_eval_timer_(in.basis_eval_timer_),
      combine_timer_(in.combine_timer_)
{
  WorkBuf.resize(AoBasisSize);
  WorkBasVdh.resize(AoBasisSize);
  WorkBasVdhdh.resize(AoBasisSize);
  if (!in.BasisIsOrbitals)
  {
    WorkOrbVdl.resize(OrbitalSetExtent);
    WorkOrbVdh.resize(OrbitalSetExtent);
    WorkOrbVdhdh.resize(OrbitalSetExtent);
  }
  LinearComboOrbitalSet::validateState();
}

std::unique_ptr<ORBITALSet> LinearComboOrbitalSet::makeReplica() const { return std::make_unique<LinearComboOrbitalSet>(*this); }

void LinearComboOrbitalSet::evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi)
{
  if (BasisIsOrbitals)
  {
    basisPtr->sumPairValues(P, iat, psi.data());
  }
  else
  {
    Vector<ValueType> basisValTemp(WorkBuf.data(0), AoBasisSize);
    basisPtr->sumPairValues(P, iat, basisValTemp.data());
    assert(psi.size() <= OrbitalSetExtent);
    OrbitalValueTable partial_coef_view(C->data(), psi.size(), AoBasisSize);
    DenseMatOps::matmul(partial_coef_view, basisValTemp, psi);
  }
}

void LinearComboOrbitalSet::finishConstruction()
{
  if (C)
    C->syncToDevice();
}

void LinearComboOrbitalSet::registerResources(WorkspacePool& resource_bundle) const
{
  basisPtr->registerResources(resource_bundle);

  auto resource_slot = resource_bundle.registerWorkspace(std::make_unique<OrbitalBatchResource>());
}

void LinearComboOrbitalSet::borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  assert(this == &orbital_list.getHead());
  auto& orbital_head = orbital_list.getDowncastHead<LinearComboOrbitalSet>();

  orbital_head.basisPtr->borrowResource(resource_bundle, gatherBasisRefs(orbital_list));

  orbital_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<OrbitalBatchResource>();
}

void LinearComboOrbitalSet::returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  assert(this == &orbital_list.getHead());
  auto& orbital_head = orbital_list.getDowncastHead<LinearComboOrbitalSet>();

  orbital_head.basisPtr->returnResource(resource_bundle, gatherBasisRefs(orbital_list));

  resource_bundle.returnWorkspace(orbital_head.batch_mem_handle_);
}

RefListWithHead<typename LinearComboOrbitalSet::localized_set_type> LinearComboOrbitalSet::gatherBasisRefs(
    const RefListWithHead<ORBITALSet>& orbital_list) const
{
  RefListWithHead<localized_set_type> ao_basis_list(*orbital_list.getDowncastHead<LinearComboOrbitalSet>().basisPtr);
  ao_basis_list.reserve(orbital_list.size());
  for (size_t iw = 0; iw < orbital_list.size(); iw++)
    ao_basis_list.push_back(*orbital_list.getDowncastElement<LinearComboOrbitalSet>(iw).basisPtr);
  return ao_basis_list;
}

void LinearComboOrbitalSet::validateState() const
{
  if (BasisIsOrbitals)
  {
    if (OrbitalSetExtent != AoBasisSize)
      throw std::runtime_error(
          "LinearComboOrbitalSet::validateState OrbitalSetExtent and AoBasisSize must be equal if BasisIsOrbitals = true!");
    if (C)
      throw std::runtime_error("LinearComboOrbitalSet::validateState C should be nullptr if BasisIsOrbitals = true!");
  }
  else
  {
    if (!C)
      throw std::runtime_error("LinearComboOrbitalSet::validateState C should not be nullptr if BasisIsOrbitals = false!");
    if (OrbitalSetExtent != C->rows())
      throw std::runtime_error("LinearComboOrbitalSet::validateState C rows doesn't match OrbitalSetExtent.");
    if (AoBasisSize != C->cols())
      throw std::runtime_error("LinearComboOrbitalSet::validateState C columns doesn't match AoBasisSize.");
  }
}

template<typename T, unsigned D, typename MemPolicy>
inline void TransposedProduct(const SoaStorage<T, D>& A, const Table2D<T, MemPolicy>& B, SoaStorage<T, D>& C)
{
  constexpr char transa = 't';
  constexpr char transb = 'n';
  constexpr T zunit(1);
  constexpr T zero(0);
  BLAS::mat_mat_mul(transa, transb, B.rows(), D, B.cols(), zunit, B.data(), B.cols(), A.data(), A.capacity(), zero, C.data(),
             C.capacity());
}

template<typename BatchArray, typename ValueList>
inline void copy_rows_to_walkers(const BatchArray& value_batch, size_t nw, size_t row_length, const ValueList& walker_rows)
{
  for (int iw = 0; iw < nw; iw++)
    std::copy_n(value_batch.ptr_at(iw, 0), row_length, walker_rows[iw].get().data());
}

template<typename BatchArray>
inline void copy_basis_batch(bool on_device, size_t count, BatchArray& basis_batch, BatchArray& orbital_batch, const char* caller)
{
  if (on_device)
  {
    int placeholder_handle = 0;
    int result_ok          = 0;
    result_ok = offloadBLAS::copy(placeholder_handle, count, basis_batch.offload_pointer(), 1, orbital_batch.offload_pointer(), 1);
    if (result_ok != 0)
      throw std::runtime_error(std::string("In ") + caller + " offloadBLAS::copy failed.");
  }
  else
    std::copy_n(basis_batch.data(), count, orbital_batch.data());
}

inline void LinearComboOrbitalSet::evaluate_vdl_impl(const vdl_type& workspace_buf,
                                             OrbitalValues& psi,
                                             OrbitalGradients& grad_psi,
                                             OrbitalValues& laplacian_psi) const
{
  const size_t out_orb_count = psi.size();
  std::copy_n(workspace_buf.data(0), out_orb_count, psi.data());
  const ValueType* restrict gx = workspace_buf.data(1);
  const ValueType* restrict gy = workspace_buf.data(2);
  const ValueType* restrict gz = workspace_buf.data(3);
  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[j][0] = gx[j];
    grad_psi[j][1] = gy[j];
    grad_psi[j][2] = gz[j];
  }
  std::copy_n(workspace_buf.data(4), out_orb_count, laplacian_psi.data());
}

inline void LinearComboOrbitalSet::evaluate_vdh_impl(const vdh_type& workspace_buf,
                                             OrbitalValues& psi,
                                             OrbitalGradients& grad_psi,
                                             SecondDerivVector& laplacian_psi) const
{
  const size_t out_orb_count = psi.size();
  std::copy_n(workspace_buf.data(0), out_orb_count, psi.data());
  const ValueType* restrict gx  = workspace_buf.data(1);
  const ValueType* restrict gy  = workspace_buf.data(2);
  const ValueType* restrict gz  = workspace_buf.data(3);
  const ValueType* restrict hxx = workspace_buf.data(4);
  const ValueType* restrict hxy = workspace_buf.data(5);
  const ValueType* restrict hxz = workspace_buf.data(6);
  const ValueType* restrict hyy = workspace_buf.data(7);
  const ValueType* restrict hyz = workspace_buf.data(8);
  const ValueType* restrict hzz = workspace_buf.data(9);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[j][0] = gx[j];
    grad_psi[j][1] = gy[j];
    grad_psi[j][2] = gz[j];

    laplacian_psi[j](0, 0) = hxx[j];
    laplacian_psi[j](0, 1) = laplacian_psi[j](1, 0) = hxy[j];
    laplacian_psi[j](0, 2) = laplacian_psi[j](2, 0) = hxz[j];
    laplacian_psi[j](1, 1)                  = hyy[j];
    laplacian_psi[j](2, 1) = laplacian_psi[j](1, 2) = hyz[j];
    laplacian_psi[j](2, 2)                  = hzz[j];
  }
}

inline void LinearComboOrbitalSet::evaluate_vdhdh_impl(const vdhdh_type& workspace_buf,
                                               int i,
                                               OrbitalValueTable& psi,
                                               OrbitalGradTable& grad_psi,
                                               SecondDerivMatrix& laplacian_psi,
                                               TripleDerivMatrix& grad_of_hessian) const
{
  const size_t out_orb_count = psi.cols();
  std::copy_n(workspace_buf.data(0), out_orb_count, psi[i]);
  const ValueType* restrict gx     = workspace_buf.data(1);
  const ValueType* restrict gy     = workspace_buf.data(2);
  const ValueType* restrict gz     = workspace_buf.data(3);
  const ValueType* restrict hxx    = workspace_buf.data(4);
  const ValueType* restrict hxy    = workspace_buf.data(5);
  const ValueType* restrict hxz    = workspace_buf.data(6);
  const ValueType* restrict hyy    = workspace_buf.data(7);
  const ValueType* restrict hyz    = workspace_buf.data(8);
  const ValueType* restrict hzz    = workspace_buf.data(9);
  const ValueType* restrict third_xxx = workspace_buf.data(10);
  const ValueType* restrict third_xxy = workspace_buf.data(11);
  const ValueType* restrict third_xxz = workspace_buf.data(12);
  const ValueType* restrict third_xyy = workspace_buf.data(13);
  const ValueType* restrict third_xyz = workspace_buf.data(14);
  const ValueType* restrict third_xzz = workspace_buf.data(15);
  const ValueType* restrict third_yyy = workspace_buf.data(16);
  const ValueType* restrict third_yyz = workspace_buf.data(17);
  const ValueType* restrict third_yzz = workspace_buf.data(18);
  const ValueType* restrict third_zzz = workspace_buf.data(19);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[i][j][0] = gx[j];
    grad_psi[i][j][1] = gy[j];
    grad_psi[i][j][2] = gz[j];

    laplacian_psi[i][j](0, 0) = hxx[j];
    laplacian_psi[i][j](0, 1) = laplacian_psi[i][j](1, 0) = hxy[j];
    laplacian_psi[i][j](0, 2) = laplacian_psi[i][j](2, 0) = hxz[j];
    laplacian_psi[i][j](1, 1)                     = hyy[j];
    laplacian_psi[i][j](2, 1) = laplacian_psi[i][j](1, 2) = hyz[j];
    laplacian_psi[i][j](2, 2)                     = hzz[j];

    grad_of_hessian[i][j][0](0, 0) = third_xxx[j];
    grad_of_hessian[i][j][0](0, 1) = third_xxy[j];
    grad_of_hessian[i][j][0](0, 2) = third_xxz[j];
    grad_of_hessian[i][j][0](1, 0) = third_xxy[j];
    grad_of_hessian[i][j][0](1, 1) = third_xyy[j];
    grad_of_hessian[i][j][0](1, 2) = third_xyz[j];
    grad_of_hessian[i][j][0](2, 0) = third_xxz[j];
    grad_of_hessian[i][j][0](2, 1) = third_xyz[j];
    grad_of_hessian[i][j][0](2, 2) = third_xzz[j];

    grad_of_hessian[i][j][1](0, 0) = third_xxy[j];
    grad_of_hessian[i][j][1](0, 1) = third_xyy[j];
    grad_of_hessian[i][j][1](0, 2) = third_xyz[j];
    grad_of_hessian[i][j][1](1, 0) = third_xyy[j];
    grad_of_hessian[i][j][1](1, 1) = third_yyy[j];
    grad_of_hessian[i][j][1](1, 2) = third_yyz[j];
    grad_of_hessian[i][j][1](2, 0) = third_xyz[j];
    grad_of_hessian[i][j][1](2, 1) = third_yyz[j];
    grad_of_hessian[i][j][1](2, 2) = third_yzz[j];

    grad_of_hessian[i][j][2](0, 0) = third_xxz[j];
    grad_of_hessian[i][j][2](0, 1) = third_xyz[j];
    grad_of_hessian[i][j][2](0, 2) = third_xzz[j];
    grad_of_hessian[i][j][2](1, 0) = third_xyz[j];
    grad_of_hessian[i][j][2](1, 1) = third_yyz[j];
    grad_of_hessian[i][j][2](1, 2) = third_yzz[j];
    grad_of_hessian[i][j][2](2, 0) = third_xzz[j];
    grad_of_hessian[i][j][2](2, 1) = third_yzz[j];
    grad_of_hessian[i][j][2](2, 2) = third_zzz[j];
  }
}

inline void LinearComboOrbitalSet::evaluate_vdhdh_impl(const vdhdh_type& workspace_buf,
                                               OrbitalValues& psi,
                                               OrbitalGradients& grad_psi,
                                               SecondDerivVector& laplacian_psi,
                                               TripleDerivVector& grad_of_hessian) const
{
  const size_t out_orb_count = psi.size();
  std::copy_n(workspace_buf.data(0), out_orb_count, psi.data());
  const ValueType* restrict gx     = workspace_buf.data(1);
  const ValueType* restrict gy     = workspace_buf.data(2);
  const ValueType* restrict gz     = workspace_buf.data(3);
  const ValueType* restrict hxx    = workspace_buf.data(4);
  const ValueType* restrict hxy    = workspace_buf.data(5);
  const ValueType* restrict hxz    = workspace_buf.data(6);
  const ValueType* restrict hyy    = workspace_buf.data(7);
  const ValueType* restrict hyz    = workspace_buf.data(8);
  const ValueType* restrict hzz    = workspace_buf.data(9);
  const ValueType* restrict third_xxx = workspace_buf.data(10);
  const ValueType* restrict third_xxy = workspace_buf.data(11);
  const ValueType* restrict third_xxz = workspace_buf.data(12);
  const ValueType* restrict third_xyy = workspace_buf.data(13);
  const ValueType* restrict third_xyz = workspace_buf.data(14);
  const ValueType* restrict third_xzz = workspace_buf.data(15);
  const ValueType* restrict third_yyy = workspace_buf.data(16);
  const ValueType* restrict third_yyz = workspace_buf.data(17);
  const ValueType* restrict third_yzz = workspace_buf.data(18);
  const ValueType* restrict third_zzz = workspace_buf.data(19);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[j][0] = gx[j];
    grad_psi[j][1] = gy[j];
    grad_psi[j][2] = gz[j];

    laplacian_psi[j](0, 0) = hxx[j];
    laplacian_psi[j](0, 1) = laplacian_psi[j](1, 0) = hxy[j];
    laplacian_psi[j](0, 2) = laplacian_psi[j](2, 0) = hxz[j];
    laplacian_psi[j](1, 1)                  = hyy[j];
    laplacian_psi[j](2, 1) = laplacian_psi[j](1, 2) = hyz[j];
    laplacian_psi[j](2, 2)                  = hzz[j];

    grad_of_hessian[j][0](0, 0) = third_xxx[j];
    grad_of_hessian[j][0](0, 1) = third_xxy[j];
    grad_of_hessian[j][0](0, 2) = third_xxz[j];
    grad_of_hessian[j][0](1, 0) = third_xxy[j];
    grad_of_hessian[j][0](1, 1) = third_xyy[j];
    grad_of_hessian[j][0](1, 2) = third_xyz[j];
    grad_of_hessian[j][0](2, 0) = third_xxz[j];
    grad_of_hessian[j][0](2, 1) = third_xyz[j];
    grad_of_hessian[j][0](2, 2) = third_xzz[j];

    grad_of_hessian[j][1](0, 0) = third_xxy[j];
    grad_of_hessian[j][1](0, 1) = third_xyy[j];
    grad_of_hessian[j][1](0, 2) = third_xyz[j];
    grad_of_hessian[j][1](1, 0) = third_xyy[j];
    grad_of_hessian[j][1](1, 1) = third_yyy[j];
    grad_of_hessian[j][1](1, 2) = third_yyz[j];
    grad_of_hessian[j][1](2, 0) = third_xyz[j];
    grad_of_hessian[j][1](2, 1) = third_xyy[j];
    grad_of_hessian[j][1](2, 2) = third_yzz[j];

    grad_of_hessian[j][2](0, 0) = third_xzz[j];
    grad_of_hessian[j][2](0, 1) = third_xyz[j];
    grad_of_hessian[j][2](0, 2) = third_xzz[j];
    grad_of_hessian[j][2](1, 0) = third_xyz[j];
    grad_of_hessian[j][2](1, 1) = third_yyz[j];
    grad_of_hessian[j][2](1, 2) = third_yzz[j];
    grad_of_hessian[j][2](2, 0) = third_xzz[j];
    grad_of_hessian[j][2](2, 1) = third_yzz[j];
    grad_of_hessian[j][2](2, 2) = third_zzz[j];
  }
}

void LinearComboOrbitalSet::evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  {
    ScopedWallTimer relative_expr(basis_eval_timer_);
    basisPtr->evaluateVdl(P, iat, WorkBuf);
  }

  if (BasisIsOrbitals)
    evaluate_vdl_impl(WorkBuf, psi, grad_psi, laplacian_psi);
  else
  {
    assert(psi.size() <= OrbitalSetExtent);
    {
      ScopedWallTimer relative_expr(combine_timer_);
      OrbitalValueTable partial_coef_view(C->data(), psi.size(), AoBasisSize);
      TransposedProduct(WorkBuf, partial_coef_view, WorkOrbVdl);
    }
    evaluate_vdl_impl(WorkOrbVdl, psi, grad_psi, laplacian_psi);
  }
}

void LinearComboOrbitalSet::batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orbital_list,
                                   const RefListWithHead<ParticleSystem>& particle_list,
                                   int iat,
                                   const RefList<OrbitalValues>& value_vec_list,
                                   const RefList<OrbitalGradients>& psi_gradient_refs,
                                   const RefList<OrbitalValues>& hess_vec_list) const
{
  assert(this == &orbital_list.getHead());
  if (!offloadEnabled_)
  {
    ORBITALSet::batch_evaluateVDL(orbital_list, particle_list, iat, value_vec_list, psi_gradient_refs, hess_vec_list);
    return;
  }

  auto& orbital_head = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
  auto& batch_vdl_arr  = orbital_head.batch_mem_handle_.fetchResource().batch_vdl_arr;

  batch_vdl_arr.resize(DIM_VDL, orbital_list.size(), OrbitalSetExtent);
  batch_evaluateVDLImplGEMM(orbital_list, particle_list, iat, batch_vdl_arr);

  const size_t nw = batch_vdl_arr.size(1);
  batch_vdl_arr.syncFromDevice();

  for (int iw = 0; iw < nw; iw++)
  {
    const size_t out_orb_count = value_vec_list[iw].get().size();
    std::copy_n(batch_vdl_arr.ptr_at(0, iw, 0), out_orb_count, value_vec_list[iw].get().data());
    const ValueType* packed_lap = batch_vdl_arr.ptr_at(1, iw, 0);
    std::transform(packed_lap, packed_lap + out_orb_count, hess_vec_list[iw].get().data(), [](const ValueType& v) { return -v; });
  }

  auto interleave_gradients = [&batch_vdl_arr](int iw, size_t count, OrbitalGradients& grad_out) {
    for (size_t cart_axis = 0; cart_axis < DIM; cart_axis++)
      BLAS::copy(count, batch_vdl_arr.ptr_at(cart_axis + 2, iw, 0), 1, &grad_out.data()[0][cart_axis], DIM);
  };

  for (int iw = 0; iw < nw; iw++)
    interleave_gradients(iw, value_vec_list[iw].get().size(), psi_gradient_refs[iw].get());
}

void LinearComboOrbitalSet::batch_evaluateVDLImplGEMM(const RefListWithHead<ORBITALSet>& orbital_list,
                                           const RefListWithHead<ParticleSystem>& particle_list,
                                           int iat,
                                           OffloadBatchVDLArray& batch_vdl_arr) const
{
  assert(this == &orbital_list.getHead());
  auto& orbital_head   = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
  auto& batch_resource       = orbital_head.batch_mem_handle_.fetchResource();
  auto& basis_vdl_batch = batch_resource.basis_vdl_batch;
  const size_t nw                   = orbital_list.size();
  const size_t wanted_orbital_count = batch_vdl_arr.size(2);
  basis_vdl_batch.resize(DIM_VDL, nw, AoBasisSize);

  {
    ScopedWallTimer relative_expr(basis_eval_timer_);
    auto ao_basis_list = orbital_head.gatherBasisRefs(orbital_list);
    basisPtr->batch_evaluateVDL(ao_basis_list, particle_list, iat, basis_vdl_batch);
  }

  if (BasisIsOrbitals)
    copy_basis_batch(offloadEnabled_, wanted_orbital_count * batch_vdl_arr.size(1) * DIM_VDL, basis_vdl_batch, batch_vdl_arr,
                     "LinearComboOrbitalSet::batch_evaluateVDLImplGEMM");
  else
  {
    ScopedWallTimer relative_expr(combine_timer_);
    assert(wanted_orbital_count <= OrbitalSetExtent);
    {
      if (!(offloadEnabled_)) {
        OrbitalValueTable partial_coef_view(C->data(), wanted_orbital_count, AoBasisSize);
        BLAS::mat_mat_mul('T', 'N',
                   wanted_orbital_count,
                   nw * DIM_VDL,
                   AoBasisSize,
                   1, partial_coef_view.data(), AoBasisSize, basis_vdl_batch.data(), AoBasisSize, 0, batch_vdl_arr.data(),
                   wanted_orbital_count);
      } else {
        auto* coef_devptr = C->offload_pointer();
        accel_ops::BLAS::mat_mat_mul(batch_resource.linalg_handle, 'T', 'N',
                            wanted_orbital_count,
                            nw * DIM_VDL,
                            AoBasisSize,
                            ValueType(1), coef_devptr, AoBasisSize, basis_vdl_batch.offload_pointer(), AoBasisSize,
                            ValueType(0), batch_vdl_arr.offload_pointer(), wanted_orbital_count);
        batch_resource.queue.sync();
      }
    }
  }
}

void LinearComboOrbitalSet::batch_evaluateValueVPsImplGEMM(const RefListWithHead<ORBITALSet>& orbital_list,
                                                const RefListWithHead<const ProbeParticleSet>& vp_group,
                                                OffloadBatchVArray& vp_phi_vals) const
{
  assert(this == &orbital_list.getHead());
  auto& orbital_head    = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
  auto& batch_resource        = orbital_head.batch_mem_handle_.fetchResource();
  auto& vp_basis_v_batch = batch_resource.vp_basis_v_batch;
  const size_t vp_total             = vp_phi_vals.size(0);
  const size_t wanted_orbital_count = vp_phi_vals.size(1);
  vp_basis_v_batch.resize(vp_total, AoBasisSize);

  auto ao_basis_list = orbital_head.gatherBasisRefs(orbital_list);
  basisPtr->batch_evaluateValueVPs(ao_basis_list, vp_group, vp_basis_v_batch);

  if (BasisIsOrbitals)
    copy_basis_batch(offloadEnabled_, OrbitalSetExtent * vp_total, vp_basis_v_batch, vp_phi_vals,
                     "LinearComboOrbitalSet::batch_evaluateValueVPsImplGEMM");
  else
  {
    ScopedWallTimer relative_expr(combine_timer_);
    assert(wanted_orbital_count <= OrbitalSetExtent);

    if (!(offloadEnabled_)) {
      OrbitalValueTable partial_coef_view(C->data(), wanted_orbital_count, AoBasisSize);
      BLAS::mat_mat_mul('T', 'N',
                 wanted_orbital_count,
                 vp_total,
                 AoBasisSize,
                 1, partial_coef_view.data(), AoBasisSize, vp_basis_v_batch.data(), AoBasisSize, 0, vp_phi_vals.data(),
                 wanted_orbital_count);
    } else {
      auto* coef_devptr = C->offload_pointer();
      accel_ops::BLAS::mat_mat_mul(batch_resource.linalg_handle, 'T', 'N',
                          wanted_orbital_count,
                          vp_total,
                          AoBasisSize,
                          ValueType(1), coef_devptr, AoBasisSize, vp_basis_v_batch.offload_pointer(), AoBasisSize, ValueType(0),
                          vp_phi_vals.offload_pointer(), wanted_orbital_count);
      batch_resource.queue.sync();
    }
  }
}

void LinearComboOrbitalSet::batch_evaluateValue(const RefListWithHead<ORBITALSet>& orbital_list,
                                     const RefListWithHead<ParticleSystem>& particle_list,
                                     int iat,
                                     const RefList<OrbitalValues>& value_vec_list) const
{
  assert(this == &orbital_list.getHead());
  if (!offloadEnabled_)
  {
    ORBITALSet::batch_evaluateValue(orbital_list, particle_list, iat, value_vec_list);
    return;
  }

  const size_t nw    = orbital_list.size();
  auto& orbital_head = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
  auto& phi_v        = orbital_head.batch_mem_handle_.fetchResource().phi_v;
  phi_v.resize(nw, OrbitalSetExtent);
  batch_evaluateValueImplGEMM(orbital_list, particle_list, iat, phi_v);

  const size_t out_orb_count = phi_v.size(1);
  phi_v.syncFromDevice();

  copy_rows_to_walkers(phi_v, nw, out_orb_count, value_vec_list);
}

void LinearComboOrbitalSet::batch_evaluateValueImplGEMM(const RefListWithHead<ORBITALSet>& orbital_list,
                                             const RefListWithHead<ParticleSystem>& particle_list,
                                             int iat,
                                             OffloadBatchVArray& phi_v) const
{
  assert(this == &orbital_list.getHead());
  auto& orbital_head = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
  const size_t nw                   = orbital_list.size();
  const size_t wanted_orbital_count = phi_v.size(1);
  auto& batch_resource     = orbital_head.batch_mem_handle_.fetchResource();
  auto& basis_v_batch = batch_resource.basis_v_batch;
  basis_v_batch.resize(nw, AoBasisSize);

  auto ao_basis_list = orbital_head.gatherBasisRefs(orbital_list);
  basisPtr->batch_evaluateValue(ao_basis_list, particle_list, iat, basis_v_batch);

  if (BasisIsOrbitals)
    copy_basis_batch(offloadEnabled_, OrbitalSetExtent * nw, basis_v_batch, phi_v, "LinearComboOrbitalSet::batch_evaluateValueImplGEMM");
  else
  {
    ScopedWallTimer relative_expr(combine_timer_);
    assert(wanted_orbital_count <= OrbitalSetExtent);

    if (!(offloadEnabled_)) {
      OrbitalValueTable partial_coef_view(C->data(), wanted_orbital_count, AoBasisSize);
      BLAS::mat_mat_mul('T', 'N',
                 wanted_orbital_count,
                 nw,
                 AoBasisSize,
                 1, partial_coef_view.data(), AoBasisSize, basis_v_batch.data(), AoBasisSize, 0, phi_v.data(),
                 wanted_orbital_count);
    } else {
      auto* coef_devptr = C->offload_pointer();
      accel_ops::BLAS::mat_mat_mul(batch_resource.linalg_handle, 'T', 'N',
                          wanted_orbital_count,
                          nw,
                          AoBasisSize,
                          ValueType(1), coef_devptr, AoBasisSize, basis_v_batch.offload_pointer(), AoBasisSize, ValueType(0),
                          phi_v.offload_pointer(), wanted_orbital_count);
      batch_resource.queue.sync();
    }
  }
}

void LinearComboOrbitalSet::batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                         const RefListWithHead<const ProbeParticleSet>& vp_group,
                                         const RefList<OrbitalValues>& trial_wf_list,
                                         const std::vector<const ValueType*>& inverseRowPtrs,
                                         std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  assert(this == &orbital_list.getHead());
  if (!offloadEnabled_)
  {
    ORBITALSet::batch_computeDetRatios(orbital_list, vp_group, trial_wf_list, inverseRowPtrs, ratio_vec_list);
    return;
  }

  auto& orbital_head = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
  auto& vp_phi_vals   = orbital_head.batch_mem_handle_.fetchResource().vp_phi_vals;

  const size_t vp_total               = ProbeParticleSet::countProbeSets(vp_group);
  const size_t wanted_orbital_count = trial_wf_list[0].get().size();
  vp_phi_vals.resize(vp_total, wanted_orbital_count);

  batch_evaluateValueVPsImplGEMM(orbital_list, vp_group, vp_phi_vals);

  if (offloadEnabled_)
  {
    const size_t nw             = vp_group.size();
    auto& invRow_dev_list = orbital_head.batch_mem_handle_.fetchResource().invRow_dev_list;
    auto& ratio_grad_buf             = orbital_head.batch_mem_handle_.fetchResource().ratio_grad_buf;

    invRow_dev_list.resize(vp_total);
    ratio_grad_buf.resize(4, vp_total);

    for (size_t iw = 0, start_cursor = 0; iw < nw; iw++)
    {
      const size_t vp_count_i = vp_group[iw].particleCount();
      std::fill_n(invRow_dev_list.begin() + start_cursor, vp_count_i, inverseRowPtrs[iw]);
      start_cursor += vp_count_i;
    }
    auto* invRow_dev_list_ptr = invRow_dev_list.data();
    auto* vp_phi_vals_ptr              = vp_phi_vals.data();
    auto* ratio_grad_buf_ptr             = ratio_grad_buf.data();
    #pragma omp target teams distribute parallel for \
        map(always,to: invRow_dev_list_ptr[:vp_total]) \
        map(to: vp_phi_vals_ptr[:vp_total*wanted_orbital_count]) \
        map(always, from: ratio_grad_buf_ptr[:vp_total])
    for (size_t ivp = 0; ivp < vp_total; ivp++)
    {
      const auto* orbital_row = vp_phi_vals_ptr + ivp * wanted_orbital_count;
      const auto* inverse_row = invRow_dev_list_ptr[ivp];
      ValueType ratio(0);
      for (size_t orbital_index = 0; orbital_index < wanted_orbital_count; orbital_index++)
        ratio += orbital_row[orbital_index] * inverse_row[orbital_index];
      ratio_grad_buf_ptr[ivp] = ratio;
    }

    for (size_t iw = 0, index = 0; iw < nw; iw++)
    {
      const size_t vp_count_i = vp_group[iw].particleCount();
      std::copy_n(ratio_grad_buf[0] + index, vp_count_i, ratio_vec_list[iw].begin());
      index += vp_count_i;
    }
  }
  else
    for (size_t iw = 0, index = 0; iw < vp_group.size(); iw++)
    {
      const size_t vp_count_i = vp_group[iw].particleCount();
      auto& ratios_w          = ratio_vec_list[iw];
      for (size_t iat = 0; iat < vp_count_i; iat++)
        ratios_w[iat] = simd::dot(vp_phi_vals.ptr_at(index++, 0), inverseRowPtrs[iw], wanted_orbital_count);
    }
}

void LinearComboOrbitalSet::computeDetRatios(const ProbeParticleSet& VP,
                                      OrbitalValues& psi,
                                      const OrbitalValues& inverse_vec,
                                      std::vector<ValueType>& ratio_values)
{
  Vector<ValueType> basisValTemp(WorkBuf.data(0), AoBasisSize);
  Vector<ValueType> invCoefScratch(WorkBuf.data(1), AoBasisSize);

  if (BasisIsOrbitals)
    std::copy_n(inverse_vec.data(), inverse_vec.size(), invCoefScratch.data());
  else
  {
    ScopedWallTimer relative_expr(combine_timer_);
    Table2D<ValueType> occupied_coefs(C->data(), inverse_vec.size(), AoBasisSize);
    DenseMatOps::matvec(occupied_coefs, inverse_vec, invCoefScratch);
  }

  for (size_t j = 0; j < VP.particleCount(); j++)
  {
    {
      ScopedWallTimer relative_expr(basis_eval_timer_);
      basisPtr->sumPairValues(VP, j, basisValTemp.data());
    }
    ratio_values[j] = simd::dot(basisValTemp.data(), invCoefScratch.data(), AoBasisSize);
  }
}

void LinearComboOrbitalSet::batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                                   const RefListWithHead<ParticleSystem>& particle_list,
                                                   int iat,
                                                   const std::vector<const ValueType*>& inverseRowPtrs,
                                                   OffloadBatchVDLArray& batch_vdl_arr,
                                                   std::vector<ValueType>& ratio_values,
                                                   std::vector<SpatialDeriv>& particle_gradient) const
{
  assert(this == &orbital_list.getHead());
  assert(batch_vdl_arr.size(0) == DIM_VDL);
  assert(batch_vdl_arr.size(1) == orbital_list.size());

  if (!offloadEnabled_)
  {
    ORBITALSet::batch_evaluateVDLandDetRatioGrads(orbital_list, particle_list, iat, inverseRowPtrs, batch_vdl_arr, ratio_values, particle_gradient);
    return;
  }

  batch_evaluateVDLImplGEMM(orbital_list, particle_list, iat, batch_vdl_arr);

  const size_t nw             = orbital_list.size();
  const size_t requested_orbitals = batch_vdl_arr.size(2);
  if (offloadEnabled_)
  {
    auto& orbital_head    = orbital_list.getDowncastHead<LinearComboOrbitalSet>();
    auto& batch_resource  = orbital_head.batch_mem_handle_.fetchResource();
    auto& invRow_dev_list = batch_resource.invRow_dev_list;
    auto& ratio_grad_buf  = batch_resource.ratio_grad_buf;

    invRow_dev_list.resize(nw);
    ratio_grad_buf.resize(4, nw);

    for (size_t iw = 0; iw < nw; iw++)
      invRow_dev_list[iw] = inverseRowPtrs[iw];

    auto* invRow_dev_list_ptr = invRow_dev_list.data();
    auto* phi_vdl_v_ptr             = batch_vdl_arr.data();
    auto* ratio_grad_buf_ptr             = ratio_grad_buf.data();
    const size_t phi_vdl_stride     = nw * requested_orbitals;

    #pragma omp target teams distribute \
        map(always,to: invRow_dev_list_ptr[:nw]) \
        map(to: phi_vdl_v_ptr[:nw*requested_orbitals]) \
        map(always, from: ratio_grad_buf_ptr[:ratio_grad_buf.size()])
    for (size_t iw = 0; iw < nw; iw++)
    {
      auto* phi_val_ptr  = phi_vdl_v_ptr + iw * requested_orbitals;
      auto* phi_dx_ptr = phi_val_ptr + phi_vdl_stride * 2;
      auto* phi_dy_ptr = phi_dx_ptr + phi_vdl_stride;
      auto* phi_dz_ptr = phi_dy_ptr + phi_vdl_stride;
      auto* cached_inv_row     = invRow_dev_list_ptr[iw];

      ValueType ratio(0), gradient_sum_x(0), gradient_sum_y(0), gradient_sum_z(0);
      #pragma omp parallel for reduction(+: ratio, gradient_sum_x, gradient_sum_y, gradient_sum_z)
      for (size_t orbital_index = 0; orbital_index < requested_orbitals; orbital_index++)
      {
        ratio += phi_val_ptr[orbital_index] * cached_inv_row[orbital_index];
        gradient_sum_x += phi_dx_ptr[orbital_index] * cached_inv_row[orbital_index];
        gradient_sum_y += phi_dy_ptr[orbital_index] * cached_inv_row[orbital_index];
        gradient_sum_z += phi_dz_ptr[orbital_index] * cached_inv_row[orbital_index];
      }

      auto* walker_out = ratio_grad_buf_ptr + iw;
      walker_out[0]      = ratio;
      walker_out[nw]     = gradient_sum_x / ratio;
      walker_out[nw * 2] = gradient_sum_y / ratio;
      walker_out[nw * 3] = gradient_sum_z / ratio;
    }

    for (size_t iw = 0; iw < nw; iw++)
      ratio_values[iw] = ratio_grad_buf[0][iw];
    for (size_t iw = 0; iw < nw; iw++)
      particle_gradient[iw] = {ratio_grad_buf[1][iw], ratio_grad_buf[2][iw], ratio_grad_buf[3][iw]};
  }
  else
    for (int iw = 0; iw < nw; iw++)
    {
      ratio_values[iw] = simd::dot(inverseRowPtrs[iw], batch_vdl_arr.ptr_at(0, iw, 0), requested_orbitals);
      SpatialDeriv phi_gradients;
      for (size_t cart_axis = 0; cart_axis < DIM; cart_axis++)
        phi_gradients[cart_axis] = simd::dot(inverseRowPtrs[iw], batch_vdl_arr.ptr_at(cart_axis + 2, iw, 0), requested_orbitals) / ratio_values[iw];
      particle_gradient[iw] = phi_gradients;
    }
}

void LinearComboOrbitalSet::evaluateVDH(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, SecondDerivVector& deriv_hpsi)
{
  basisPtr->evaluateVDH(P, iat, WorkBasVdh);
  if (BasisIsOrbitals)
    evaluate_vdh_impl(WorkBasVdh, psi, grad_psi, deriv_hpsi);
  else
  {
    assert(psi.size() <= OrbitalSetExtent);
    OrbitalValueTable partial_coef_view(C->data(), psi.size(), AoBasisSize);
    TransposedProduct(WorkBasVdh, partial_coef_view, WorkOrbVdh);
    evaluate_vdh_impl(WorkOrbVdh, psi, grad_psi, deriv_hpsi);
  }
}

void LinearComboOrbitalSet::evaluateVDHDH(const ParticleSystem& P,
                                  int iat,
                                  OrbitalValues& psi,
                                  OrbitalGradients& grad_psi,
                                  SecondDerivVector& deriv_hpsi,
                                  TripleDerivVector& grad_of_hessian)
{

  basisPtr->evaluateVDHDH(P, iat, WorkBasVdhdh);
  if (BasisIsOrbitals)
    evaluate_vdhdh_impl(WorkBasVdhdh, psi, grad_psi, deriv_hpsi, grad_of_hessian);
  else
  {
    assert(psi.size() <= OrbitalSetExtent);
    OrbitalValueTable partial_coef_view(C->data(), psi.size(), AoBasisSize);
    TransposedProduct(WorkBasVdhdh, partial_coef_view, WorkOrbVdhdh);
    evaluate_vdhdh_impl(WorkOrbVdhdh, psi, grad_psi, deriv_hpsi, grad_of_hessian);
  }
}

inline void LinearComboOrbitalSet::evaluate_vdl_impl(const vdl_type& workspace_buf,
                                             int i,
                                             OrbitalValueTable& log_slater_value,
                                             OrbitalGradTable& grad_logdet,
                                             OrbitalValueTable& laplacian_logdet) const
{
  const size_t out_orb_count = log_slater_value.cols();
  std::copy_n(workspace_buf.data(0), out_orb_count, log_slater_value[i]);
  const ValueType* restrict gx = workspace_buf.data(1);
  const ValueType* restrict gy = workspace_buf.data(2);
  const ValueType* restrict gz = workspace_buf.data(3);
  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_logdet[i][j][0] = gx[j];
    grad_logdet[i][j][1] = gy[j];
    grad_logdet[i][j][2] = gz[j];
  }
  std::copy_n(workspace_buf.data(4), out_orb_count, laplacian_logdet[i]);
}

inline void LinearComboOrbitalSet::evaluate_vdh_impl(const vdh_type& workspace_buf,
                                             int i,
                                             OrbitalValueTable& psi,
                                             OrbitalGradTable& grad_psi,
                                             SecondDerivMatrix& laplacian_psi) const
{
  const size_t out_orb_count = psi.cols();
  std::copy_n(workspace_buf.data(0), out_orb_count, psi[i]);
  const ValueType* restrict gx  = workspace_buf.data(1);
  const ValueType* restrict gy  = workspace_buf.data(2);
  const ValueType* restrict gz  = workspace_buf.data(3);
  const ValueType* restrict hxx = workspace_buf.data(4);
  const ValueType* restrict hxy = workspace_buf.data(5);
  const ValueType* restrict hxz = workspace_buf.data(6);
  const ValueType* restrict hyy = workspace_buf.data(7);
  const ValueType* restrict hyz = workspace_buf.data(8);
  const ValueType* restrict hzz = workspace_buf.data(9);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[i][j][0] = gx[j];
    grad_psi[i][j][1] = gy[j];
    grad_psi[i][j][2] = gz[j];

    laplacian_psi[i][j](0, 0) = hxx[j];
    laplacian_psi[i][j](0, 1) = laplacian_psi[i][j](1, 0) = hxy[j];
    laplacian_psi[i][j](0, 2) = laplacian_psi[i][j](2, 0) = hxz[j];
    laplacian_psi[i][j](1, 1)                     = hyy[j];
    laplacian_psi[i][j](2, 1) = laplacian_psi[i][j](1, 2) = hyz[j];
    laplacian_psi[i][j](2, 2)                     = hzz[j];
  }
}

void LinearComboOrbitalSet::evaluate_by_particle(const ParticleSystem& P,
                                         int first,
                                         int last,
                                         OrbitalValueTable& log_slater_value,
                                         OrbitalGradTable& grad_logdet,
                                         OrbitalValueTable& laplacian_logdet)
{
  if (BasisIsOrbitals)
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateVdl(P, iat, WorkBuf);
      evaluate_vdl_impl(WorkBuf, i, log_slater_value, grad_logdet, laplacian_logdet);
    }
  }
  else
  {
    assert(log_slater_value.cols() <= OrbitalSetExtent);
    OrbitalValueTable partial_coef_view(C->data(), log_slater_value.cols(), AoBasisSize);
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateVdl(P, iat, WorkBuf);
      TransposedProduct(WorkBuf, partial_coef_view, WorkOrbVdl);
      evaluate_vdl_impl(WorkOrbVdl, i, log_slater_value, grad_logdet, laplacian_logdet);
    }
  }
}

void LinearComboOrbitalSet::evaluate_by_particle(const ParticleSystem& P,
                                         int first,
                                         int last,
                                         OrbitalValueTable& log_slater_value,
                                         OrbitalGradTable& grad_logdet,
                                         SecondDerivMatrix& hess_logdet)
{
  if (BasisIsOrbitals)
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateVDH(P, iat, WorkBasVdh);
      evaluate_vdh_impl(WorkBasVdh, i, log_slater_value, grad_logdet, hess_logdet);
    }
  }
  else
  {
    assert(log_slater_value.cols() <= OrbitalSetExtent);
    OrbitalValueTable partial_coef_view(C->data(), log_slater_value.cols(), AoBasisSize);
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateVDH(P, iat, WorkBasVdh);
      TransposedProduct(WorkBasVdh, partial_coef_view, WorkOrbVdh);
      evaluate_vdh_impl(WorkOrbVdh, i, log_slater_value, grad_logdet, hess_logdet);
    }
  }
}

void LinearComboOrbitalSet::evaluate_by_particle(const ParticleSystem& P,
                                         int first,
                                         int last,
                                         OrbitalValueTable& log_slater_value,
                                         OrbitalGradTable& grad_logdet,
                                         SecondDerivMatrix& hess_logdet,
                                         TripleDerivMatrix& third_logdet)
{
  if (BasisIsOrbitals)
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateVDHDH(P, iat, WorkBasVdhdh);
      evaluate_vdhdh_impl(WorkBasVdhdh, i, log_slater_value, grad_logdet, hess_logdet, third_logdet);
    }
  }
  else
  {
    assert(log_slater_value.cols() <= OrbitalSetExtent);
    OrbitalValueTable partial_coef_view(C->data(), log_slater_value.cols(), AoBasisSize);
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateVDHDH(P, iat, WorkBasVdhdh);
      TransposedProduct(WorkBasVdhdh, partial_coef_view, WorkOrbVdhdh);
      evaluate_vdhdh_impl(WorkOrbVdhdh, i, log_slater_value, grad_logdet, hess_logdet, third_logdet);
    }
  }
}

void LinearComboOrbitalSet::computeGradSourceRow(const ParticleSystem& P,
                                          int iel,
                                          const ParticleSystem& emitter,
                                          int source_atom_index,
                                          OrbitalGradients& orbital_grad_vec)
{
  if (BasisIsOrbitals)
  {
    basisPtr->evaluateIonGradV(P, iel, emitter, source_atom_index, WorkBuf);
    fill_ion_grad_row_impl(WorkBuf, orbital_grad_vec);
  }
  else
  {
    basisPtr->evaluateIonGradV(P, iel, emitter, source_atom_index, WorkBuf);
    TransposedProduct(WorkBuf, *C, WorkOrbVdl);
    fill_ion_grad_row_impl(WorkOrbVdl, orbital_grad_vec);
  }
}

inline void LinearComboOrbitalSet::fill_ion_derivs_vdl_impl(const vdhdh_type& workspace_buf,
                                                      int i,
                                                      OrbitalGradTable& grad_psi,
                                                      SecondDerivMatrix& ionHessian,
                                                      OrbitalGradTable& ionLapGrad) const
{
  const size_t out_orb_count         = grad_psi.cols();
  const ValueType* restrict gx     = workspace_buf.data(1);
  const ValueType* restrict gy     = workspace_buf.data(2);
  const ValueType* restrict gz     = workspace_buf.data(3);
  const ValueType* restrict hxx    = workspace_buf.data(4);
  const ValueType* restrict hxy    = workspace_buf.data(5);
  const ValueType* restrict hxz    = workspace_buf.data(6);
  const ValueType* restrict hyy    = workspace_buf.data(7);
  const ValueType* restrict hyz    = workspace_buf.data(8);
  const ValueType* restrict hzz    = workspace_buf.data(9);
  const ValueType* restrict third_xxx = workspace_buf.data(10);
  const ValueType* restrict third_xxy = workspace_buf.data(11);
  const ValueType* restrict third_xxz = workspace_buf.data(12);
  const ValueType* restrict third_xyy = workspace_buf.data(13);
  const ValueType* restrict third_xzz = workspace_buf.data(15);
  const ValueType* restrict third_yyy = workspace_buf.data(16);
  const ValueType* restrict third_yyz = workspace_buf.data(17);
  const ValueType* restrict third_yzz = workspace_buf.data(18);
  const ValueType* restrict third_zzz = workspace_buf.data(19);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[i][j][0] = -gx[j];
    grad_psi[i][j][1] = -gy[j];
    grad_psi[i][j][2] = -gz[j];

    ionHessian[i][j](0, 0) = -hxx[j];
    ionHessian[i][j](0, 1) = ionHessian[i][j](1, 0) = -hxy[j];
    ionHessian[i][j](0, 2) = ionHessian[i][j](2, 0) = -hxz[j];
    ionHessian[i][j](1, 1)                     = -hyy[j];
    ionHessian[i][j](2, 1) = ionHessian[i][j](1, 2) = -hyz[j];
    ionHessian[i][j](2, 2)                     = -hzz[j];

    ionLapGrad[i][j][0] = -(third_xxx[j] + third_xyy[j] + third_xzz[j]);
    ionLapGrad[i][j][1] = -(third_xxy[j] + third_yyy[j] + third_yzz[j]);
    ionLapGrad[i][j][2] = -(third_xxz[j] + third_yyz[j] + third_zzz[j]);
  }
}

void LinearComboOrbitalSet::evaluateSourceDerivatives(const ParticleSystem& P,
                                       int first,
                                       int last,
                                       const ParticleSystem& emitter,
                                       int source_atom_index,
                                       OrbitalGradTable& orbital_grad_vec)
{
  if (BasisIsOrbitals)
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateIonGradV(P, iat, emitter, source_atom_index, WorkBuf);
      fill_ion_grad_impl(WorkBuf, i, orbital_grad_vec);
    }
  }
  else
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateIonGradV(P, iat, emitter, source_atom_index, WorkBuf);
      TransposedProduct(WorkBuf, *C, WorkOrbVdl);
      fill_ion_grad_impl(WorkOrbVdl, i, orbital_grad_vec);
    }
  }
}

void LinearComboOrbitalSet::evaluateSourceDerivatives(const ParticleSystem& P,
                                       int first,
                                       int last,
                                       const ParticleSystem& emitter,
                                       int source_atom_index,
                                       OrbitalGradTable& src_grads,
                                       SecondDerivMatrix& src_hessians,
                                       OrbitalGradTable& src_lapl_grads)
{
  if (BasisIsOrbitals)
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateIonGradVDL(P, iat, emitter, source_atom_index, WorkBasVdhdh);
      fill_ion_derivs_vdl_impl(WorkBasVdhdh, i, src_grads, src_hessians, src_lapl_grads);
    }
  }
  else
  {
    for (size_t i = 0, iat = first; iat < last; i++, iat++)
    {
      basisPtr->evaluateIonGradVDL(P, iat, emitter, source_atom_index, WorkBasVdhdh);
      TransposedProduct(WorkBasVdhdh, *C, WorkOrbVdhdh);
      fill_ion_derivs_vdl_impl(WorkOrbVdhdh, i, src_grads, src_hessians, src_lapl_grads);
    }
  }
}

inline void LinearComboOrbitalSet::fill_ion_grad_row_impl(const vdl_type& workspace_buf, OrbitalGradients& grad_psi) const
{
  const size_t out_orb_count     = grad_psi.size();
  const ValueType* restrict gx = workspace_buf.data(1);
  const ValueType* restrict gy = workspace_buf.data(2);
  const ValueType* restrict gz = workspace_buf.data(3);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[j][0] = -gx[j];
    grad_psi[j][1] = -gy[j];
    grad_psi[j][2] = -gz[j];
  }
}

inline void LinearComboOrbitalSet::fill_ion_grad_impl(const vdl_type& workspace_buf, int i, OrbitalGradTable& grad_psi) const
{
  const size_t out_orb_count     = grad_psi.cols();
  const ValueType* restrict gx = workspace_buf.data(1);
  const ValueType* restrict gy = workspace_buf.data(2);
  const ValueType* restrict gz = workspace_buf.data(3);

  for (size_t j = 0; j < out_orb_count; j++)
  {
    grad_psi[i][j][0] = -gx[j];
    grad_psi[i][j][1] = -gy[j];
    grad_psi[i][j][2] = -gz[j];
  }
}

void LinearComboOrbitalSet::rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy)
{
  if (!reuse_saved_copy)
    *Coef_backup = *C;
  BLAS::mat_mat_mul('N', 'T', AoBasisSize, OrbitalSetExtent, OrbitalSetExtent, WorkFloatType(1.0), Coef_backup->data(), AoBasisSize,
             rot_unitary.data(), OrbitalSetExtent, WorkFloatType(0.0), C->data(), AoBasisSize);
  C->syncToDevice();

}

}
