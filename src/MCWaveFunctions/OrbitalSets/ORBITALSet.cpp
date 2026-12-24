

#include "ORBITALSet.h"
#include "Transport/MpiContext.h"
#include "MathKernels/DenseMatOps.h"
#include "CoreData/AttributeCollection.h"
#include "CPU/VECTORIZED/inner_product.hpp"
#include "MiscTools/TraceScopeLog.h"
#include "hdf/h5io_store.h"
#include <limits>

namespace simlib
{
template<typename T>
OrbitalSetT<T>::OrbitalSetT(const std::string& buffer_label, size_t size) : estimator_name_(buffer_label), OrbitalSetExtent(size)
{}

template<typename T>
std::unique_ptr<OrbitalSetT<T>> OrbitalSetT<T>::makeReplica() const
{ throw std::runtime_error("Missing  OrbitalSetT<T>::makeReplica for " + classIdentifier()); }

template<typename T>
void OrbitalSetT<T>::evaluateValuesOnly(const ParticleSystem& P, int iat, ScalarVectorT<ValueAtPrecision<float, ValueType>>& psi)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluateValuesOnly for float precision.");
}

template<typename T>
void OrbitalSetT<T>::evaluateValuesOnly(const ParticleSystem& P, int iat, ScalarVectorT<ValueAtPrecision<double, ValueType>>& psi)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluateValuesOnly for double precision.");
}

template<typename T>
void OrbitalSetT<T>::evaluateVdl(const ParticleSystem& P,
                             int iat,
                             ScalarVectorT<ValueAtPrecision<float, ValueType>>& psi,
                             GradientVectorT<ValueAtPrecision<float, ValueType>>& grad_psi,
                             ScalarVectorT<ValueAtPrecision<float, ValueType>>& laplacian_psi)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluateVdl for float precision.");
}

template<typename T>
void OrbitalSetT<T>::evaluateVdl(const ParticleSystem& P,
                             int iat,
                             ScalarVectorT<ValueAtPrecision<double, ValueType>>& psi,
                             GradientVectorT<ValueAtPrecision<double, ValueType>>& grad_psi,
                             ScalarVectorT<ValueAtPrecision<double, ValueType>>& laplacian_psi)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluateVdl for double precision.");
}

template<typename T>
void OrbitalSetT<T>::computeDetRatios(const ProbeParticleSet& VP,
                                   OrbitalValues& psi,
                                   const OrbitalValues& inverse_vec,
                                   std::vector<ValueType>& ratio_values)
{
  assert(psi.size() == inverse_vec.size());
  for (int iat = 0; iat < VP.particleCount(); ++iat)
  {
    evaluateValuesOnly(VP, iat, psi);
    ratio_values[iat] = simd::dot(psi.data(), inverse_vec.data(), psi.size());
  }
}

template<typename T>
void OrbitalSetT<T>::evaluateDetSpinMixedRatios(const ProbeParticleSet& VP,
                                         OrbitalValues& psi,
                                         const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                         const OrbitalValues& inverse_line,
                                         std::vector<ValueType>& ratio_values)
{ throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluateDetSpinMixedRatios"); }

template<typename T>
void OrbitalSetT<T>::batch_computeDetRatios(const RefListWithHead<OrbitalSetT>& orbital_list,
                                      const RefListWithHead<const ProbeParticleSet>& vp_group,
                                      const RefList<OrbitalValues>& trial_wf_list,
                                      const std::vector<const ValueType*>& inverseRowPtrs,
                                      std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  assert(this == &orbital_list.getHead());
  for (int iw = 0; iw < orbital_list.size(); iw++)
  {
    Vector<ValueType> cached_inv_row(const_cast<ValueType*>(inverseRowPtrs[iw]), trial_wf_list[iw].get().size());
    orbital_list[iw].computeDetRatios(vp_group[iw], trial_wf_list[iw], cached_inv_row, ratio_vec_list[iw]);
  }
}

template<typename T>
void OrbitalSetT<T>::batch_evaluateDetSpinMixedRatios(
    const RefListWithHead<OrbitalSetT>& orbital_list,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    const RefList<OrbitalValues>& trial_wf_list,
    const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
    const std::vector<const ValueType*>& inverseRowPtrs,
    std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  assert(this == &orbital_list.getHead());
  for (int iw = 0; iw < orbital_list.size(); iw++)
  {
    Vector<ValueType> cached_inv_row(const_cast<ValueType*>(inverseRowPtrs[iw]), trial_wf_list[iw].get().size());
    orbital_list[iw].evaluateDetSpinMixedRatios(vp_group[iw], trial_wf_list[iw], spin_factor_pair_list[iw], cached_inv_row,
                                         ratio_vec_list[iw]);
  }
}

template<typename T>
void OrbitalSetT<T>::evaluateVDL_spin(const ParticleSystem& P,
                                  int iat,
                                  OrbitalValues& psi,
                                  OrbitalGradients& grad_psi,
                                  OrbitalValues& laplacian_psi,
                                  OrbitalValues& spin_deriv)
{ throw std::runtime_error("Need specialization of ORBITALSet::evaluateVDL_spin"); }

template<typename T>
void OrbitalSetT<T>::batch_evaluateVDL(const RefListWithHead<OrbitalSetT>& orbital_list,
                                const RefListWithHead<ParticleSystem>& particle_list,
                                int iat,
                                const RefList<OrbitalValues>& value_vec_list,
                                const RefList<OrbitalGradients>& psi_gradient_refs,
                                const RefList<OrbitalValues>& hess_vec_list) const
{
  assert(this == &orbital_list.getHead());
  for (int iw = 0; iw < orbital_list.size(); iw++)
    orbital_list[iw].evaluateVdl(particle_list[iw], iat, value_vec_list[iw], psi_gradient_refs[iw], hess_vec_list[iw]);
}

template<typename T>
void OrbitalSetT<T>::batch_evaluateValue(const RefListWithHead<OrbitalSetT>& orbital_list,
                                  const RefListWithHead<ParticleSystem>& particle_list,
                                  int iat,
                                  const RefList<OrbitalValues>& value_vec_list) const
{
  assert(this == &orbital_list.getHead());
  for (int iw = 0; iw < orbital_list.size(); iw++)
    orbital_list[iw].evaluateValuesOnly(particle_list[iw], iat, value_vec_list[iw]);
}

template<typename T>
void OrbitalSetT<T>::batch_evaluateVdlWithSpin(const RefListWithHead<OrbitalSetT>& orbital_list,
                                        const RefListWithHead<ParticleSystem>& particle_list,
                                        int iat,
                                        const RefList<OrbitalValues>& value_vec_list,
                                        const RefList<OrbitalGradients>& psi_gradient_refs,
                                        const RefList<OrbitalValues>& hess_vec_list,
                                        StagedMatrix<ComplexNum>& batch_spin_deriv) const
{ throw std::runtime_error(classIdentifier() + "::batch_evaluateVdlWithSpin() is not supported. \n"); }

template<typename T>
void OrbitalSetT<T>::batch_evaluateVDLandDetRatioGrads(const RefListWithHead<OrbitalSetT>& orbital_list,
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
  const size_t nw             = orbital_list.size();
  const size_t requested_orbitals = batch_vdl_arr.size(2);
  OrbitalGradients grad_vals(requested_orbitals);
  for (int iw = 0; iw < nw; iw++)
  {
    OrbitalValues phi_v(batch_vdl_arr.ptr_at(0, iw, 0), requested_orbitals);
    OrbitalValues lapl_vals(batch_vdl_arr.ptr_at(1, iw, 0), requested_orbitals);
    orbital_list[iw].evaluateVdl(particle_list[iw], iat, phi_v, grad_vals, lapl_vals);

    ratio_values[iw] = simd::dot(inverseRowPtrs[iw], phi_v.data(), requested_orbitals);
    particle_gradient[iw]  = simd::dot(inverseRowPtrs[iw], grad_vals.data(), requested_orbitals) / ratio_values[iw];

    for (size_t orbital_index = 0; orbital_index < requested_orbitals; orbital_index++)
      lapl_vals[orbital_index] = -lapl_vals[orbital_index];
    for (size_t cart_axis = 0; cart_axis < DIM; cart_axis++)
    {
      ValueType* grad_comp_out = batch_vdl_arr.ptr_at(cart_axis + 2, iw, 0);
      for (size_t orbital_index = 0; orbital_index < requested_orbitals; orbital_index++)
        grad_comp_out[orbital_index] = grad_vals[orbital_index][cart_axis];
    }
  }
  batch_vdl_arr.syncToDevice();
}

template<typename T>
void OrbitalSetT<T>::batch_evaluateVdlAndRatioGradsSpin(const RefListWithHead<OrbitalSetT>& orbital_list,
                                                        const RefListWithHead<ParticleSystem>& particle_list,
                                                        int iat,
                                                        const std::vector<const ValueType*>& inverseRowPtrs,
                                                        OffloadBatchVDLArray& batch_vdl_arr,
                                                        std::vector<ValueType>& ratio_values,
                                                        std::vector<SpatialDeriv>& particle_gradient,
                                                        std::vector<ValueType>& spin_gradient_out) const
{
  throw std::runtime_error("Need specialization of " + classIdentifier() +
                           "::batch_evaluateVdlAndRatioGradsSpin(). \n");
}

template<typename T>
void OrbitalSetT<T>::evaluateThirdOrderLogdet(const ParticleSystem& P, int first, int last, TripleDerivMatrix& third_logdet)
{ throw std::runtime_error("Need specialization of ORBITALSet::evaluateThirdOrderLogdet(). \n"); }

template<typename T>
void OrbitalSetT<T>::evaluate_spin_logdet_untransposed(const ParticleSystem& P,
                                           int first,
                                           int last,
                                           OrbitalValueTable& log_slater_value,
                                           OrbitalGradTable& grad_logdet,
                                           OrbitalValueTable& laplacian_logdet,
                                           OrbitalValueTable& spin_deriv_logdet)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() +
                           "::evaluate_spin_logdet_untransposed(P,iat,psi,grad_psi,laplacian_logdet, dspin_logdet) (vector quantities)\n");
}

template<typename T>
void OrbitalSetT<T>::batch_evaluate_untransposed(const RefListWithHead<OrbitalSetT>& orbital_list,
                                         const RefListWithHead<ParticleSystem>& particle_list,
                                         int first,
                                         int last,
                                         const RefList<OrbitalValueTable>& ln_det_list,
                                         const RefList<OrbitalGradTable>& grad_ln_det_list,
                                         const RefList<OrbitalValueTable>& hess_ln_det_list) const
{
  assert(this == &orbital_list.getHead());
  for (int iw = 0; iw < orbital_list.size(); iw++)
    orbital_list[iw].evaluate_by_particle(particle_list[iw], first, last, ln_det_list[iw], grad_ln_det_list[iw], hess_ln_det_list[iw]);
}

template<typename T>
void OrbitalSetT<T>::evaluate_by_particle(const ParticleSystem& P,
                                      int first,
                                      int last,
                                      ScalarMatrixT<ValueAtPrecision<float, ValueType>>& log_slater_value,
                                      GradientMatrixT<ValueAtPrecision<float, ValueType>>& grad_logdet,
                                      ScalarMatrixT<ValueAtPrecision<float, ValueType>>& laplacian_logdet)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluate_by_particle for float precision.\n");
}

template<typename T>
void OrbitalSetT<T>::evaluate_by_particle(const ParticleSystem& P,
                                      int first,
                                      int last,
                                      ScalarMatrixT<ValueAtPrecision<double, ValueType>>& log_slater_value,
                                      GradientMatrixT<ValueAtPrecision<double, ValueType>>& grad_logdet,
                                      ScalarMatrixT<ValueAtPrecision<double, ValueType>>& laplacian_logdet)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() + "::evaluate_by_particle for double precision.\n");
}

template<typename T>
void OrbitalSetT<T>::evaluate_by_particle(const ParticleSystem& P,
                                      int first,
                                      int last,
                                      OrbitalValueTable& log_slater_value,
                                      OrbitalGradTable& grad_logdet,
                                      SecondDerivMatrix& hess_logdet)
{ throw std::runtime_error("Need specialization of ORBITALSet::evaluate_by_particle() for hess_logdet. \n"); }

template<typename T>
void OrbitalSetT<T>::evaluate_by_particle(const ParticleSystem& P,
                                      int first,
                                      int last,
                                      OrbitalValueTable& log_slater_value,
                                      OrbitalGradTable& grad_logdet,
                                      SecondDerivMatrix& hess_logdet,
                                      TripleDerivMatrix& third_logdet)
{ throw std::runtime_error("Need specialization of ORBITALSet::evaluate_by_particle() for third_logdet. \n"); }

template<typename T>
void OrbitalSetT<T>::evaluateVDH(const ParticleSystem& P,
                             int iat,
                             OrbitalValues& psi,
                             OrbitalGradients& grad_psi,
                             SecondDerivVector& hessians_out)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() +
                           "::tally_walker_energies(P,iat,psi,grad_psi,deriv_hpsi) (vector quantities)\n");
}

template<typename T>
void OrbitalSetT<T>::evaluateVDHDH(const ParticleSystem& P,
                               int iat,
                               OrbitalValues& psi,
                               OrbitalGradients& grad_psi,
                               SecondDerivVector& hessians_out,
                               TripleDerivVector& third_derivs)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() +
                           "::tally_walker_energies(P,iat,psi,grad_psi,deriv_hpsi,grad_of_hessian) (vector quantities)\n");
}

template<typename T>
void OrbitalSetT<T>::computeGradSourceRow(const ParticleSystem& P,
                                       int iel,
                                       const ParticleSystem& emitter,
                                       int source_atom_index,
                                       OrbitalGradients& orbital_grad_vec)
{
  if (supportsIonDerivs())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::computeGradSourceRow "
                           "must be overloaded when the ORBITALSet has ion derivatives.");
}

template<typename T>
void OrbitalSetT<T>::syncVariableIndices(const TunableParamSet& active)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::syncVariableIndices "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::collectOptimizerDerivs(ParticleSystem& P,
                                     const TunableParamSet& optimizable_params,
                                     Vector<ValueType>& logpsi_param_derivs,
                                     Vector<ValueType>& param_deriv_local_op,
                                     const int& StartSlot,
                                     const int& EndSlot)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::collectOptimizerDerivs "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::collectOptimizerDerivsWF(ParticleSystem& P,
                                       const TunableParamSet& optimizable_params,
                                       Vector<ValueType>& logpsi_param_derivs,
                                       int StartSlot,
                                       int EndSlot)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::collectOptimizerDerivsWF "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                             const TunableParamSet& optimizable_params,
                                             const std::vector<ValueType>& weight_values,
                                             const std::vector<ValueType>& coeff_ratio_vals,
                                             Vector<ValueType>& param_deriv_local_op,
                                             int StartSlot,
                                             int EndSlot)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::computeWeightedDerivRatios "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                                   const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                                   const TunableParamSet& optimizable_params,
                                                   OrbitalValues& psi,
                                                   const OrbitalValues& inverse_vec,
                                                   const std::vector<ValueType>& weight_values,
                                                   const std::vector<ValueType>& coeff_ratio_vals,
                                                   Vector<ValueType>& param_deriv_local_op,
                                                   int StartSlot,
                                                   int EndSlot)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::computeWeightedSpinorDerivRatios "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::collectOptimizerDerivs(ParticleSystem& P,
                                     const TunableParamSet& optimizable_params,
                                     Vector<ValueType>& logpsi_param_derivs,
                                     Vector<ValueType>& param_deriv_local_op,
                                     const ValueType& waveValueNow,
                                     const std::vector<ValueType>& Amplitude,
                                     const std::vector<size_t>& coeff_to_up_det,
                                     const std::vector<size_t>& coeff_to_dn_det,
                                     const OrbitalValues& uniqueVals_up,
                                     const OrbitalValues& uniqueVals_dn,
                                     const OrbitalGradTable& grad_mat_up,
                                     const OrbitalGradTable& grad_mat_dn,
                                     const OrbitalValueTable& lapl_mat_up,
                                     const OrbitalValueTable& lapl_mat_dn,
                                     const OrbitalValueTable& slater_mat_up,
                                     const OrbitalValueTable& slater_mat_dn,
                                     const OrbitalValueTable& slater_inv_up,
                                     const OrbitalValueTable& slater_inv_dn,
                                     const OrbitalGradTable& Basis_gradients,
                                     const OrbitalValueTable& orbital_lapl_mat,
                                     const std::vector<int>& packedList_up,
                                     const size_t N1,
                                     const size_t N2,
                                     const size_t NP1,
                                     const size_t NP2,
                                     const std::vector<std::vector<int>>& index_to_elecs)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::collectOptimizerDerivs "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::collectOptimizerDerivsWF(ParticleSystem& P,
                                       const TunableParamSet& optimizable_params,
                                       Vector<ValueType>& logpsi_param_derivs,
                                       const PreciseValue& waveValueNow,
                                       const std::vector<ValueType>& Amplitude,
                                       const std::vector<size_t>& coeff_to_up_det,
                                       const std::vector<size_t>& coeff_to_dn_det,
                                       const OrbitalValues& uniqueVals_up,
                                       const OrbitalValues& uniqueVals_dn,
                                       const OrbitalValueTable& slater_mat_up,
                                       const OrbitalValueTable& slater_mat_dn,
                                       const OrbitalValueTable& slater_inv_up,
                                       const OrbitalValueTable& slater_inv_dn,
                                       const std::vector<int>& packedList_up,
                                       const std::vector<std::vector<int>>& index_to_elecs)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::collectOptimizerDerivsWF "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::evaluateSourceDerivatives(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    const ParticleSystem& emitter,
                                    int source_atom_index,
                                    OrbitalGradTable& orbital_grad_vec)
{
  if (supportsIonDerivs())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::evaluateSourceDerivatives "
                           "must be overloaded when the ORBITALSet has ion derivatives.");
}

template<typename T>
void OrbitalSetT<T>::evaluateSourceDerivatives(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    const ParticleSystem& emitter,
                                    int source_atom_index,
                                    OrbitalGradTable& src_grads,
                                    SecondDerivMatrix& src_hessians,
                                    OrbitalGradTable& src_lapl_grads)
{
  if (supportsIonDerivs())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::evaluateSourceDerivatives "
                           "must be overloaded when the ORBITALSet has ion derivatives.");
}

template<typename T>
void OrbitalSetT<T>::evaluateStrainDeriv(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    const int mu,
                                    const int nu,
                                    OrbitalValueTable& strain_vals)
{
  for (int i = 0; i < last - first; ++i)
    for (int orbital_idx = 0; orbital_idx < strain_vals.cols(); ++orbital_idx)
      strain_vals(i, orbital_idx) = ValueType(0.0);
}

template<typename T>
void OrbitalSetT<T>::evaluateStrainDeriv(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    const int mu,
                                    const int nu,
                                    OrbitalValueTable& strain_vals,
                                    OrbitalGradTable& strain_grads,
                                    OrbitalValueTable& strain_lapls)
{
  for (int iat = first, i = 0; iat < last; ++iat, ++i)
  {
    OrbitalValues val_line(strain_vals.cols());
    OrbitalGradients grad_line(strain_grads.cols());
    SecondDerivVector hess_line(strain_lapls.cols());

    evaluateVDH(P, iat, val_line, grad_line, hess_line);

    for (int orbital_idx = 0; orbital_idx < strain_vals.cols(); ++orbital_idx)
    {
      strain_vals(i, orbital_idx) = ValueType(0.0);

      strain_grads(i, orbital_idx)     = SpatialDeriv();
      strain_grads(i, orbital_idx)[mu] = -grad_line[orbital_idx][nu];

      strain_lapls(i, orbital_idx) = ValueType(-2.0) * hess_line[orbital_idx](mu, nu);
    }
  }
}

template<typename T>
void OrbitalSetT<T>::evaluateStrainDerivAll(const ParticleSystem& P,
                                       int first,
                                       int last,
                                       StrainScalarMatrices& strain_vals,
                                       StrainGradientMatrices& strain_grads,
                                       StrainScalarMatrices& strain_lapls)
{
  const int orbitals_in_set = strain_vals[0].cols();
  OrbitalValues val_line(orbitals_in_set);
  OrbitalGradients grad_line(orbitals_in_set);
  SecondDerivVector hess_line(orbitals_in_set);
  for (int iat = first, i = 0; iat < last; ++iat, ++i)
  {
    evaluateVDH(P, iat, val_line, grad_line, hess_line);
    for (int mu = 0; mu < CORE_DIM; ++mu)
      for (int nu = 0; nu < CORE_DIM; ++nu)
      {
        const int c = mu * CORE_DIM + nu;
        for (int orbital_idx = 0; orbital_idx < orbitals_in_set; ++orbital_idx)
        {
          strain_vals[c](i, orbital_idx) = ValueType(0.0);

          strain_grads[c](i, orbital_idx)     = SpatialDeriv();
          strain_grads[c](i, orbital_idx)[mu] = -grad_line[orbital_idx][nu];

          strain_lapls[c](i, orbital_idx) = ValueType(-2.0) * hess_line[orbital_idx](mu, nu);
        }
      }
  }
}

template<typename T>
void OrbitalSetT<T>::evaluate_spin_derivative(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalValues& grad_psi)
{
  throw std::runtime_error("Need specialization of " + classIdentifier() +
                           "::evaluate_spin_derivative(P,iat,psi,grad_psi) (vector quantities)\n");
}

template<typename T>
void OrbitalSetT<T>::gatherOptimizableRefs(UniqueTunableRefs&)
{
  if (hasOptimizableOrbitals())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::gatherOptimizableRefs "
                           "must be overloaded when the ORBITALSet is optimizable.");
}

template<typename T>
void OrbitalSetT<T>::summary_report(const std::string& pad) const
{
  run_log() << pad << "size = " << size() << std::endl;
  run_log() << pad << "state info:" << std::endl;
  run_log().flush();
}

template<typename T>
void OrbitalSetT<T>::rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy)
{
  if (acceptsRotation())
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::rotateOrbitals "
                           "must be overloaded when the ORBITALSet supports rotation.");
  else
    throw std::logic_error("Bug!! " + classIdentifier() +
                           "::rotateOrbitals "
                           "gets called while the ORBITALSet doesn't support rotation.");
}

template class OrbitalSetT<double>;
template class OrbitalSetT<std::complex<double>>;
template class OrbitalSetT<float>;
template class OrbitalSetT<std::complex<float>>;


}
