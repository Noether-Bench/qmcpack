#include "RotatedOrbitals.h"
#include "MathKernels/DenseMatOps.h"
#include "MathKernels/InvDetKernels.h"
#include "CPU/BLAS.hpp"
#include "io/hdf/h5io_store.h"
#include "type_traits/complex_support.hpp"

namespace simlib
{
namespace
{
void enumerateActivePairs(int nel, int nmo, std::vector<std::pair<int, int>>& rot_pairs)
{
  for (int i = 0; i < nel; i++)
    for (int j = nel; j < nmo; j++)
      rot_pairs.emplace_back(i, j);
}

void enumerateFullPairs(int nel, int nmo, std::vector<std::pair<int, int>>& rot_pairs)
{
  rot_pairs.reserve(nmo * (nmo - 1) / 2);

  for (int i = 0; i < nel; i++)
    for (int j = nel; j < nmo; j++)
      rot_pairs.emplace_back(i, j);

  for (int i = 0; i < nel; i++)
    for (int j = i + 1; j < nel; j++)
      rot_pairs.emplace_back(i, j);

  for (int i = nel; i < nmo; i++)
    for (int j = i + 1; j < nmo; j++)
      rot_pairs.emplace_back(i, j);
}
} // namespace

RotatedOrbitals::RotatedOrbitals(const std::string& buffer_label, std::unique_ptr<ORBITALSet>&& spos)
    : ORBITALSet(buffer_label, spos->getOrbitalExtent()),
      TunableObject(buffer_label),
      base_orbitals_(std::move(spos)),
      major_electron_count_(0),
      coeffs_given_(false),
      rotate_orbitals_timer_(allocGlobalTimer("RotatedOrbitals::apply_active_params", timer_level_detailed))
{}

RotatedOrbitals::~RotatedOrbitals() {}

std::unique_ptr<ORBITALSet> RotatedOrbitals::makeReplica() const
{
  auto copied_instance = std::make_unique<RotatedOrbitals>(estimator_name_, std::unique_ptr<ORBITALSet>(base_orbitals_->makeReplica()));

  copied_instance->coeff_list_          = this->coeff_list_;
  copied_instance->coeffs_given_ = this->coeffs_given_;
  copied_instance->active_rotation_pairs_  = this->active_rotation_pairs_;
  copied_instance->full_rotation_pairs_ = this->full_rotation_pairs_;
  copied_instance->myParams           = this->myParams;
  copied_instance->fullOptValues_      = this->fullOptValues_;
  return copied_instance;
}

void RotatedOrbitals::readParamsFromSkew(const RotationPairList& rot_pairs,
                                                       const OrbitalValueTable& rot_unitary,
                                                       std::vector<ValueType>& param)
{
  assert(rot_pairs.size() == param.size());

  for (int i = 0; i < rot_pairs.size(); i++)
  {
    const int p = rot_pairs[i].first;
    const int q = rot_pairs[i].second;
    param[i]    = rot_unitary[q][p];
  }
}

void RotatedOrbitals::saveOptParams(h5io_store& output_archive)
{
  output_archive.push("RotatedOrbitals");

  output_archive.push("rotation_global");
  const std::string global_dataset_name = std::string("rotation_global_") + ORBITALSet::displayName();

  output_archive.write(fullOptValues_, global_dataset_name);
  output_archive.pop();

  output_archive.push("rotation_params");
  std::string active_dataset_name_out = std::string("rotation_params_") + ORBITALSet::displayName();

  std::vector<ValueType> params(active_rotation_pairs_.size());
  auto* stored_real_view = (WorkFloatType*)params.data();
  for (int i = 0; i < myParams.size(); i++)
    stored_real_view[i] = myParams[i];

  output_archive.write(params, active_dataset_name_out);
  output_archive.pop();

  output_archive.pop();
}

void RotatedOrbitals::log_skew_matrix(const OrbitalValueTable& mat, OrbitalValueTable& output)
{
  const int n = mat.rows();
  std::vector<ValueType> herm_input(n * n, 0);
  std::vector<WorkFloatType> real_left_vecs(n * n, 0);
  std::vector<std::complex<WorkFloatType>> cplx_result(n * n, 0);
  std::vector<std::complex<WorkFloatType>> cplx_left_vecs(n * n, 0);
  std::vector<std::complex<WorkFloatType>> cplx_scratch(n * n, 0);

  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      herm_input[i + n * j] = mat[i][j];

  char LEFT_EIGVEC_MODE('V');
  char RIGHT_EIGVEC_MODE('N');
  int N(n);
  int LDA(n);
  int WORK_SIZE(-1);
  int info = 0;

#ifndef MC_COMPLEX
  std::vector<WorkFloatType> eigenvalue_real_parts(n, 0);
  std::vector<WorkFloatType> eigenvalue_imag_parts(n, 0);
  std::vector<WorkFloatType> work(1, 0);
  LAPACK::eig_general(&LEFT_EIGVEC_MODE, &RIGHT_EIGVEC_MODE, &N, &herm_input.at(0), &LDA, &eigenvalue_real_parts.at(0), &eigenvalue_imag_parts.at(0), &real_left_vecs.at(0), &LDA, nullptr, &LDA,
               &work.at(0), &WORK_SIZE, &info);
  WORK_SIZE = int(work[0]);
  work.resize(WORK_SIZE);
  LAPACK::eig_general(&LEFT_EIGVEC_MODE, &RIGHT_EIGVEC_MODE, &N, &herm_input.at(0), &LDA, &eigenvalue_real_parts.at(0), &eigenvalue_imag_parts.at(0), &real_left_vecs.at(0), &LDA, nullptr, &LDA,
               &work.at(0), &WORK_SIZE, &info);
#else
  std::vector<ValueType> eval(n, 0);
  std::vector<ValueType> work(1, 0);
  std::vector<WorkFloatType> real_scratch(2 * n, 0);
  LAPACK::eig_general(&LEFT_EIGVEC_MODE, &RIGHT_EIGVEC_MODE, &N, &herm_input.at(0), &LDA, &eval.at(0), &cplx_left_vecs.at(0), &LDA, nullptr, &LDA, &work.at(0),
               &WORK_SIZE, &real_scratch.at(0), &info);
  WORK_SIZE = int(work[0].real());
  work.resize(WORK_SIZE);
  LAPACK::eig_general(&LEFT_EIGVEC_MODE, &RIGHT_EIGVEC_MODE, &N, &herm_input.at(0), &LDA, &eval.at(0), &cplx_left_vecs.at(0), &LDA, nullptr, &LDA, &work.at(0),
               &WORK_SIZE, &real_scratch.at(0), &info);
#endif
  if (info != 0)
  {
    std::ostringstream msg;
    msg << "eig_hermitian failed with info = " << info << " in RotatedOrbitals::log_skew_matrix";
    throw std::runtime_error(msg.str());
  }

  for (int i = 0; i < n; ++i)
  {
    for (int j = 0; j < n; ++j)
    {
#ifndef MC_COMPLEX
      auto tmp = (i == j) ? std::log(std::complex<WorkFloatType>(eigenvalue_real_parts[i], eigenvalue_imag_parts[i])) : std::complex<WorkFloatType>(0.0, 0.0);
      if (eigenvalue_imag_parts[j] > 0.0)
      {
        cplx_left_vecs[i + j * n]       = std::complex<WorkFloatType>(real_left_vecs[i + j * n], real_left_vecs[i + (j + 1) * n]);
        cplx_left_vecs[i + (j + 1) * n] = std::complex<WorkFloatType>(real_left_vecs[i + j * n], -real_left_vecs[i + (j + 1) * n]);
      }
      else if (!(eigenvalue_imag_parts[j] < 0.0))
      {
        cplx_left_vecs[i + j * n] = std::complex<WorkFloatType>(real_left_vecs[i + j * n], 0.0);
      }
#else
      auto tmp = (i == j) ? std::log(eval[i]) : ValueType(0.0);
#endif
      cplx_result[i + j * n] = tmp;
    }
  }

  WorkFloatType one(1.0);
  WorkFloatType zero(0.0);
  BLAS::mat_mat_mul('N', 'N', n, n, n, one, &cplx_left_vecs.at(0), n, &cplx_result.at(0), n, zero, &cplx_scratch.at(0), n);
  BLAS::mat_mat_mul('N', 'C', n, n, n, one, &cplx_scratch.at(0), n, &cplx_left_vecs.at(0), n, zero, &cplx_result.at(0), n);

  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
    {
#ifndef MC_COMPLEX
      if (cplx_result[i + n * j].imag() > 1e-12)
      {
        run_log() << "warning: large imaginary value in antisymmetric full_matrix: (i,j) = (" << i << "," << j
                  << "), im = " << cplx_result[i + n * j].imag() << std::endl;
      }
      output[i][j] = cplx_result[i + n * j].real();
#else
      output[i][j] = cplx_result[i + n * j];
#endif
    }
}

RefListWithHead<ORBITALSet> RotatedOrbitals::gatherOrbitalRefs(const RefListWithHead<ORBITALSet>& orbital_list)
{
  auto& orbital_head = orbital_list.getDowncastHead<RotatedOrbitals>();
  const auto nw    = orbital_list.size();
  RefListWithHead<ORBITALSet> base_orbital_list(*orbital_head.base_orbitals_);
  base_orbital_list.reserve(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    RotatedOrbitals& rot = orbital_list.getDowncastElement<RotatedOrbitals>(iw);
    base_orbital_list.emplace_back(*rot.base_orbitals_);
  }
  return base_orbital_list;
}

void RotatedOrbitals::registerResources(WorkspacePool& resource_bundle) const { base_orbitals_->registerResources(resource_bundle); }

void RotatedOrbitals::borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.borrowResource(resource_bundle, base_orbital_list);
}

void RotatedOrbitals::returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.returnResource(resource_bundle, base_orbital_list);
}

void RotatedOrbitals::storeRotationValues(const std::vector<WorkFloatType>& input_values)
{
  const size_t rotation_param_total = (!(ComplexTrait<ValueType>::value) ? (input_values.size()) : (input_values.size() / 2));
  coeff_list_.resize(rotation_param_total);

  if (!input_values.empty())
  {
    auto* stored_real_view = (WorkFloatType*)coeff_list_.data();
    std::copy(input_values.begin(), input_values.end(), stored_real_view);
  }

  coeffs_given_ = true;
}

void RotatedOrbitals::batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                       const RefListWithHead<const ProbeParticleSet>& vp_group,
                                       const RefList<OrbitalValues>& trial_wf_list,
                                       const std::vector<const ValueType*>& inverseRowPtrs,
                                       std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_computeDetRatios(base_orbital_list, vp_group, trial_wf_list, inverseRowPtrs, ratio_vec_list);
}

void RotatedOrbitals::batch_evaluateValue(const RefListWithHead<ORBITALSet>& orbital_list,
                                   const RefListWithHead<ParticleSystem>& particle_list,
                                   int iat,
                                   const RefList<OrbitalValues>& value_vec_list) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_evaluateValue(base_orbital_list, particle_list, iat, value_vec_list);
}

void RotatedOrbitals::batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orbital_list,
                                 const RefListWithHead<ParticleSystem>& particle_list,
                                 int iat,
                                 const RefList<OrbitalValues>& value_vec_list,
                                 const RefList<OrbitalGradients>& psi_gradient_refs,
                                 const RefList<OrbitalValues>& hess_vec_list) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_evaluateVDL(base_orbital_list, particle_list, iat, value_vec_list, psi_gradient_refs, hess_vec_list);
}

void RotatedOrbitals::batch_evaluateVdlWithSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                                         const RefListWithHead<ParticleSystem>& particle_list,
                                         int iat,
                                         const RefList<OrbitalValues>& value_vec_list,
                                         const RefList<OrbitalGradients>& psi_gradient_refs,
                                         const RefList<OrbitalValues>& hess_vec_list,
                                         StagedMatrix<ComplexNum>& batch_spin_deriv) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_evaluateVdlWithSpin(base_orbital_list, particle_list, iat, value_vec_list, psi_gradient_refs, hess_vec_list, batch_spin_deriv);
}

void RotatedOrbitals::batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                                 const RefListWithHead<ParticleSystem>& particle_list,
                                                 int iat,
                                                 const std::vector<const ValueType*>& inverseRowPtrs,
                                                 OffloadBatchVDLArray& batch_vdl_arr,
                                                 std::vector<ValueType>& ratio_values,
                                                 std::vector<SpatialDeriv>& particle_gradient) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_evaluateVDLandDetRatioGrads(base_orbital_list, particle_list, iat, inverseRowPtrs, batch_vdl_arr, ratio_values, particle_gradient);
}

void RotatedOrbitals::batch_evaluateVdlAndRatioGradsSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                                                         const RefListWithHead<ParticleSystem>& particle_list,
                                                         int iat,
                                                         const std::vector<const ValueType*>& inverseRowPtrs,
                                                         OffloadBatchVDLArray& batch_vdl_arr,
                                                         std::vector<ValueType>& ratio_values,
                                                         std::vector<SpatialDeriv>& particle_gradient,
                                                         std::vector<ValueType>& spin_gradient_out) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_evaluateVdlAndRatioGradsSpin(base_orbital_list, particle_list, iat, inverseRowPtrs, batch_vdl_arr, ratio_values, particle_gradient,
                                                spin_gradient_out);
}

void RotatedOrbitals::batch_evaluate_untransposed(const RefListWithHead<ORBITALSet>& orbital_list,
                                          const RefListWithHead<ParticleSystem>& particle_list,
                                          int first,
                                          int last,
                                          const RefList<OrbitalValueTable>& ln_det_list,
                                          const RefList<OrbitalGradTable>& grad_ln_det_list,
                                          const RefList<OrbitalValueTable>& hess_ln_det_list) const
{
  auto base_orbital_list = gatherOrbitalRefs(orbital_list);
  auto& lead_member  = base_orbital_list.getHead();
  lead_member.batch_evaluate_untransposed(base_orbital_list, particle_list, first, last, ln_det_list, grad_ln_det_list, hess_ln_det_list);
}

void RotatedOrbitals::applyParamValuesExclusive(const TunableParamSet& active)
{
  const size_t active_rot_count = active_rotation_pairs_.size();
  std::vector<ValueType> step_params(active_rot_count);

  auto* step_real_view = (WorkFloatType*)step_params.data();
  for (int i = 0; i < myParams.size(); i++)
  {
    int loc                   = myParams.mirror_sign(i);
    step_real_view[i] = active[loc] - myParams[i];
    myParams[i]                 = active[loc];
  }

  std::vector<ValueType> prior_params(full_rotation_pairs_.size());
  std::copy_n(fullOptValues_.data(), fullOptValues_.size(), prior_params.data());

  composeRotationDelta(step_params, prior_params, fullOptValues_);
}

void RotatedOrbitals::restoreOptParams(h5io_store& hin)
{
  hin.push("RotatedOrbitals", false);

  bool has_global_group = hin.entry_is_group("rotation_global");

  if (has_global_group)
  {
    hin.push("rotation_global", false);
    const std::string global_dataset_name = std::string("rotation_global_") + ORBITALSet::displayName();

    std::vector<int> sizes(1);
    if (!hin.queryExtent<ValueType>(global_dataset_name, sizes))
      throw std::runtime_error("Failed to read rotation_global in VP file");

    if (fullOptValues_.size() != sizes[0])
    {
      std::ostringstream err_msg_stream;
      err_msg_stream << "Expected number of full rotation parameters (" << fullOptValues_.size()
              << ") does not match ordinal in file (" << sizes[0] << ")";
      throw std::runtime_error(err_msg_stream.str());
    }
    hin.read(fullOptValues_, global_dataset_name);

    hin.pop();

    applyFullParamSet(fullOptValues_, true);
  }
  else
  {
    throw std::runtime_error("Error.  No global rotation group in h5.  Abort.");
  }

  hin.push("rotation_params", false);
  std::string active_dataset_name_in = std::string("rotation_params_") + ORBITALSet::displayName();

  std::vector<int> sizes(1);
  if (!hin.queryExtent<ValueType>(active_dataset_name_in, sizes))
    throw std::runtime_error("Failed to read rotation_params in VP file");

  int actual_param_count = ComplexTrait<ValueType>::value ? 2 * sizes[0] : sizes[0];
  int param_tally        = myParams.size();
  if (param_tally != actual_param_count)
  {
    std::ostringstream err_msg_stream;
    err_msg_stream << "Expected number of rotation parameters (" << param_tally << ") does not match ordinal in file ("
            << actual_param_count << ")";
    throw std::runtime_error(err_msg_stream.str());
  }

  std::vector<ValueType> params(sizes[0]);
  hin.read(params, active_dataset_name_in);
  auto* stored_real_view = (WorkFloatType*)params.data();
  for (int i = 0; i < param_tally; i++)
    myParams[i] = stored_real_view[i];

  hin.pop();

  hin.pop();
}

void RotatedOrbitals::defineOptParams(const size_t nel)
{
  if (nel > major_electron_count_ && myParams.size() == 0)
  {
    major_electron_count_ = nel;

    const size_t nmo = base_orbitals_->getOrbitalExtent();

    RotationPairList created_active_rot_pairs;

    RotationPairList created_full_rot_pairs;

    enumerateFullPairs(nel, nmo, created_full_rot_pairs);

    enumerateActivePairs(nel, nmo, created_active_rot_pairs);

    defineOptParams(created_active_rot_pairs, created_full_rot_pairs);
  }
}

void RotatedOrbitals::defineOptParams(const RotationPairList& active_rot_list, const RotationPairList& full_rot_list)
{
  const size_t nmo = base_orbitals_->getOrbitalExtent();

  active_rotation_pairs_ = active_rot_list;

  full_rotation_pairs_ = full_rot_list;

  run_log() << "Orbital rotation using global rotation" << std::endl;

  int active_param_count = active_rotation_pairs_.size();

  if (coeffs_given_)
    if (active_param_count != coeff_list_.size())
      throw std::runtime_error(
          "The number of supplied orbital rotation parameters does not match ordinal prdouced by the slater "
          "term_weights. \n");

  auto addOptParam = [this](const int i, const int p, const int q, TunableParamSet& optimizable_params,
                                  std::vector<ValueType>& params, bool take_real) {
    std::stringstream labelBuf;
    std::string label = take_real ? "_r" : "_i";
    labelBuf << estimator_name_ << "_orb_rot_" << (p < 10 ? "0" : "") << (p < 100 ? "0" : "") << (p < 1000 ? "0" : "") << p << "_"
         << (q < 10 ? "0" : "") << (q < 100 ? "0" : "") << (q < 1000 ? "0" : "") << q << label;

    if (coeffs_given_)
      optimizable_params.insert(labelBuf.str(), take_real ? std::real(params[i]) : std::imag(params[i]));
    else
      optimizable_params.insert(labelBuf.str(), 0.0);
  };

  myParams.clear();
  for (int i = 0; i < active_param_count; i++)
  {
    const int p = active_rotation_pairs_[i].first;
    const int q = active_rotation_pairs_[i].second;
    addOptParam(i, p, q, myParams, coeff_list_, true);
    if constexpr (ComplexTrait<ValueType>::value)
      addOptParam(i, p, q, myParams, coeff_list_, false);
  }

  const size_t full_rot_count = full_rotation_pairs_.size();
  fullOptValues_.resize(full_rot_count);
  for (int i = 0; i < full_rot_count; i++)
    fullOptValues_[i] = (coeffs_given_ && i < active_rotation_pairs_.size()) ? coeff_list_[i] : 0.0;

  if (true)
  {
    run_log() << std::string(16, ' ') << "Parameter name" << std::string(15, ' ') << "NumScalar\n";
    myParams.print(run_log());
  }

  if (coeffs_given_)
  {
    const size_t N = active_rotation_pairs_.size();
    std::vector<ValueType> param(N);
    auto* param_real_view = (WorkFloatType*)param.data();
    for (size_t i = 0; i < myParams.size(); i++)
      param_real_view[i] = myParams[i];
    apply_active_params(param, false);
  }
}

void RotatedOrbitals::apply_active_params(const std::vector<ValueType>& param, bool reuse_saved_copy)
{
  assert(param.size() == active_rotation_pairs_.size());

  const size_t nmo = base_orbitals_->getOrbitalExtent();
  OrbitalValueTable rot_unitary(nmo, nmo);

  fillSkewMatrix(active_rotation_pairs_, param, rot_unitary);

  matrix_exp_skew(rot_unitary);
  {
    ScopedWallTimer relative_expr(rotate_orbitals_timer_);
    base_orbitals_->rotateOrbitals(rot_unitary, reuse_saved_copy);
  }
}

void RotatedOrbitals::deriveUpdatedParams(const std::vector<ValueType>& step_params,
                                         const std::vector<ValueType>& prior_params,
                                         const RotationPairList& optimized_rot_pairs,
                                         const RotationPairList& full_rot_pairs,
                                         std::vector<ValueType>& updated_params,
                                         OrbitalValueTable& updated_unitary)
{
  assert(step_params.size() == optimized_rot_pairs.size());
  assert(prior_params.size() == full_rot_pairs.size());
  assert(updated_params.size() == full_rot_pairs.size());

  const size_t nmo = updated_unitary.rows();
  assert(updated_unitary.rows() == updated_unitary.cols());

  OrbitalValueTable prior_unitary(nmo, nmo);

  fillSkewMatrix(full_rot_pairs, prior_params, prior_unitary);
  matrix_exp_skew(prior_unitary);

  OrbitalValueTable step_unitary(nmo, nmo);

  fillSkewMatrix(optimized_rot_pairs, step_params, step_unitary);
  matrix_exp_skew(step_unitary);

  BLAS::mat_mat_mul('N', 'N', nmo, nmo, nmo, 1.0, step_unitary.data(), nmo, prior_unitary.data(), nmo, 0.0, updated_unitary.data(),
             nmo);

  OrbitalValueTable skew_log_result(nmo, nmo);
  log_skew_matrix(updated_unitary, skew_log_result);
  readParamsFromSkew(full_rot_pairs, skew_log_result, updated_params);
}

void RotatedOrbitals::applyFullParamSet(const std::vector<ValueType>& full_rot_values, bool reuse_saved_copy)
{
  assert(full_rot_values.size() == full_rotation_pairs_.size());

  const size_t nmo = base_orbitals_->getOrbitalExtent();
  OrbitalValueTable rot_unitary(nmo, nmo);
  rot_unitary = ValueType(0);

  fillSkewMatrix(full_rotation_pairs_, full_rot_values, rot_unitary);

  matrix_exp_skew(rot_unitary);
  base_orbitals_->rotateOrbitals(rot_unitary, reuse_saved_copy);
}

void RotatedOrbitals::fillSkewMatrix(const RotationPairList& rot_pairs,
                                               const std::vector<ValueType>& param,
                                               OrbitalValueTable& rot_unitary)
{
  assert(rot_pairs.size() == param.size());

  rot_unitary = 0.0;

  for (int i = 0; i < rot_pairs.size(); i++)
  {
    const int p       = rot_pairs[i].first;
    const int q       = rot_pairs[i].second;
    const ValueType x = param[i];

    rot_unitary[q][p] = x;
    rot_unitary[p][q] = -simlib::conj(x);
  }
}

void RotatedOrbitals::composeRotationDelta(const std::vector<ValueType>& step_params,
                                     const std::vector<ValueType>& prior_params,
                                     std::vector<ValueType>& updated_params)
{
  const size_t nmo = base_orbitals_->getOrbitalExtent();
  OrbitalValueTable updated_unitary(nmo, nmo);
  deriveUpdatedParams(step_params, prior_params, active_rotation_pairs_, full_rotation_pairs_, updated_params, updated_unitary);

  {
    ScopedWallTimer relative_expr(rotate_orbitals_timer_);
    base_orbitals_->rotateOrbitals(updated_unitary, true);
  }
}

void RotatedOrbitals::matrix_exp_skew(OrbitalValueTable& mat)
{
  const int n = mat.rows();
  std::vector<std::complex<WorkFloatType>> herm_input(n * n, 0);
  std::vector<WorkFloatType> eval(n, 0);
  std::vector<std::complex<WorkFloatType>> work(2 * n, 0);
  std::vector<WorkFloatType> real_scratch(3 * n, 0);
  std::vector<std::complex<WorkFloatType>> diag_phase(n * n, 0);
  std::vector<std::complex<WorkFloatType>> transform_tmp(n * n, 0);
  for (int i = 0; i < n; ++i)
  {
    for (int j = i; j < n; ++j)
    {
      herm_input[i + n * j] = std::complex<WorkFloatType>(std::imag(mat[i][j]), -1.0 * std::real(mat[i][j]));
      herm_input[j + n * i] = std::complex<WorkFloatType>(-std::imag(mat[i][j]), 1.0 * std::real(mat[i][j]));
    }
  }
  char VECTOR_MODE('V');
  char TRIANGLE_PART('U');
  int N(n);
  int LDA(n);
  int WORK_SIZE(2 * n);
  int info = 0;
  LAPACK::eig_hermitian(VECTOR_MODE, TRIANGLE_PART, N, &herm_input.at(0), LDA, &eval.at(0), &work.at(0), WORK_SIZE, &real_scratch.at(0), info);
  if (info != 0)
  {
    std::ostringstream msg;
    msg << "eig_hermitian failed with info = " << info << " in RotatedOrbitals::matrix_exp_skew";
    throw std::runtime_error(msg.str());
  }
  for (int i = 0; i < n; ++i)
  {
    for (int j = 0; j < n; ++j)
    {
      diag_phase[i + j * n] = (i == j) ? std::exp(std::complex<WorkFloatType>(0.0, eval[i])) : std::complex<WorkFloatType>(0.0, 0.0);
    }
  }

  BLAS::mat_mat_mul('N', 'C', n, n, n, std::complex<WorkFloatType>(1.0, 0), &diag_phase.at(0), n, &herm_input.at(0), n,
             std::complex<WorkFloatType>(0.0, 0.0), &transform_tmp.at(0), n);
  BLAS::mat_mat_mul('N', 'N', n, n, n, std::complex<WorkFloatType>(1.0, 0), &herm_input.at(0), n, &transform_tmp.at(0), n,
             std::complex<WorkFloatType>(0.0, 0.0), &diag_phase.at(0), n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      assign_with_type_cast(diag_phase[i + n * j], mat[i][j]);
}

}
