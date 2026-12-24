

#ifndef SIMLIB_ORBITALSET_BASE_H
#define SIMLIB_ORBITALSET_BASE_H

#include <array>
#include "CoreContainers/CoreArray.h"
#include "SpatialSets/ParticleSystem.h"
#include "SpatialSets/ProbeParticleSet.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include "MCWaveFunctions/TunableObject.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
class WorkspacePool;

template<typename T>
class OrbitalSetT
{
public:
  enum
  {
    DIM     = CORE_DIM,
    DIM_VDL = CORE_DIM + 2
  };
  using ValueType         = T;
  using PointVec           = MCTraits::BasePrecisionTypes::PointVec;
  using IndexInteger         = MCTraits::IndexInteger;
  using WorkFloatType          = typename OrbitalTypeTraits<ValueType>::WorkFloatType;
  using ComplexNum       = std::complex<WorkFloatType>;
  using SpatialDeriv          = typename OrbitalTypeTraits<ValueType>::SpatialDeriv;
  using PreciseValue     = ValueAtPrecision<CORE_PRECISION_FULL, ValueType>;
  using OrbitalValues       = typename OrbitalTypeTraits<ValueType>::OrbitalValues;
  using OrbitalValueTable       = typename OrbitalTypeTraits<ValueType>::OrbitalValueTable;
  using OrbitalGradients        = typename OrbitalTypeTraits<ValueType>::OrbitalGradients;
  using OrbitalGradTable        = typename OrbitalTypeTraits<ValueType>::OrbitalGradTable;
  using SecondDerivVector        = typename OrbitalTypeTraits<ValueType>::SecondDerivVector;
  using SecondDerivMatrix        = typename OrbitalTypeTraits<ValueType>::SecondDerivMatrix;
  using TripleDerivVector         = typename OrbitalTypeTraits<ValueType>::GradOfHessVector;
  using TripleDerivMatrix         = typename OrbitalTypeTraits<ValueType>::GradOfHessMatrix;
  using OrbitalByName            = std::map<std::string, const std::unique_ptr<const OrbitalSetT>>;
  using OffloadBatchVDLArray = NdArray<ValueType, 3, PageLockedMappedAllocator<ValueType>>;
  using OffloadBatchVArray   = NdArray<ValueType, 2, PageLockedMappedAllocator<ValueType>>;
  template<typename DT>
  using StagedMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using ScalarVectorT      = typename OrbitalTypeTraits<DT>::OrbitalValues;
  template<typename DT>
  using ScalarMatrixT      = typename OrbitalTypeTraits<DT>::OrbitalValueTable;
  template<typename DT>
  using GradientVectorT       = typename OrbitalTypeTraits<DT>::OrbitalGradients;
  template<typename DT>
  using GradientMatrixT       = typename OrbitalTypeTraits<DT>::OrbitalGradTable;
  template<typename DT>
  using HessianVectorT       = typename OrbitalTypeTraits<DT>::SecondDerivVector;
  template<typename DT>
  using HessianMatrixT       = typename OrbitalTypeTraits<DT>::SecondDerivMatrix;
  template<typename DT>
  using ThirdDerivVectorT        = typename OrbitalTypeTraits<DT>::GradOfHessVector;
  template<typename DT>
  using ThirdDerivMatrixT        = typename OrbitalTypeTraits<DT>::GradOfHessMatrix;

  OrbitalSetT(const std::string& buffer_label, size_t size);

  virtual ~OrbitalSetT() = default;

  inline int size() const { return OrbitalSetExtent; }

  void summary_report(const std::string& pad = "") const;

  virtual void print_report(const std::string& pad = "") const { summary_report(pad); }


  inline int getOrbitalExtent() const { return OrbitalSetExtent; }

  virtual bool hasOptimizableOrbitals() const { return false; }

  virtual void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs);

  virtual void syncVariableIndices(const TunableParamSet& active);

  virtual bool acceptsRotation() const { return false; }

  virtual bool supportsIonDerivs() const { return false; }

  virtual void snapshotParamsForRotation() {}

  virtual bool supportsDeviceOffload() const { return false; }

  virtual void validateState() const {}
  virtual void rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy = false);

  virtual void collectOptimizerDerivs(ParticleSystem& P,
                                   const TunableParamSet& optimizable_params,
                                   Vector<ValueType>& logpsi_param_derivs,
                                   Vector<ValueType>& param_deriv_local_op,
                                   const int& StartSlot,
                                   const int& EndSlot);

  virtual void collectOptimizerDerivsWF(ParticleSystem& P,
                                     const TunableParamSet& optimizable_params,
                                     Vector<ValueType>& logpsi_param_derivs,
                                     int StartSlot,
                                     int EndSlot);

  virtual void collectOptimizerDerivs(ParticleSystem& P,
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
                                   const std::vector<std::vector<int>>& index_to_elecs);

  virtual void collectOptimizerDerivsWF(ParticleSystem& P,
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
                                     const std::vector<std::vector<int>>& index_to_elecs);

  virtual void evaluateValuesOnly(const ParticleSystem& P, int iat, ScalarVectorT<ValueAtPrecision<float, ValueType>>& psi);
  virtual void evaluateValuesOnly(const ParticleSystem& P, int iat, ScalarVectorT<ValueAtPrecision<double, ValueType>>& psi);

  virtual void computeDetRatios(const ProbeParticleSet& VP,
                                 OrbitalValues& psi,
                                 const OrbitalValues& inverse_vec,
                                 std::vector<ValueType>& ratio_values);

  virtual void evaluateDetSpinMixedRatios(const ProbeParticleSet& VP,
                                       OrbitalValues& psi,
                                       const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                       const OrbitalValues& inverse_line,
                                       std::vector<ValueType>& ratio_values);


  virtual void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                           const TunableParamSet& optimizable_params,
                                           const std::vector<ValueType>& weight_values,
                                           const std::vector<ValueType>& coeff_ratio_vals,
                                           Vector<ValueType>& param_deriv_local_op,
                                           int StartSlot,
                                           int EndSlot);

  virtual void computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                                 const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                                 const TunableParamSet& optimizable_params,
                                                 OrbitalValues& psi,
                                                 const OrbitalValues& inverse_vec,
                                                 const std::vector<ValueType>& weight_values,
                                                 const std::vector<ValueType>& coeff_ratio_vals,
                                                 Vector<ValueType>& param_deriv_local_op,
                                                 int StartSlot,
                                                 int EndSlot);


  virtual void batch_computeDetRatios(const RefListWithHead<OrbitalSetT>& orbital_list,
                                    const RefListWithHead<const ProbeParticleSet>& vp_group,
                                    const RefList<OrbitalValues>& trial_wf_list,
                                    const std::vector<const ValueType*>& inverseRowPtrs,
                                    std::vector<std::vector<ValueType>>& ratio_vec_list) const;

  virtual void batch_evaluateDetSpinMixedRatios(const RefListWithHead<OrbitalSetT>& orbital_list,
                                          const RefListWithHead<const ProbeParticleSet>& vp_group,
                                          const RefList<OrbitalValues>& trial_wf_list,
                                          const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                          const std::vector<const ValueType*>& inverseRowPtrs,
                                          std::vector<std::vector<ValueType>>& ratio_vec_list) const;

  virtual void evaluateVdl(const ParticleSystem& P,
                           int iat,
                           ScalarVectorT<ValueAtPrecision<float, ValueType>>& psi,
                           GradientVectorT<ValueAtPrecision<float, ValueType>>& grad_psi,
                           ScalarVectorT<ValueAtPrecision<float, ValueType>>& laplacian_psi);

  virtual void evaluateVdl(const ParticleSystem& P,
                           int iat,
                           ScalarVectorT<ValueAtPrecision<double, ValueType>>& psi,
                           GradientVectorT<ValueAtPrecision<double, ValueType>>& grad_psi,
                           ScalarVectorT<ValueAtPrecision<double, ValueType>>& laplacian_psi);

  virtual void evaluateVDL_spin(const ParticleSystem& P,
                                int iat,
                                OrbitalValues& psi,
                                OrbitalGradients& grad_psi,
                                OrbitalValues& laplacian_psi,
                                OrbitalValues& spin_deriv);

  virtual void batch_evaluateValue(const RefListWithHead<OrbitalSetT>& orbital_list,
                                const RefListWithHead<ParticleSystem>& particle_list,
                                int iat,
                                const RefList<OrbitalValues>& value_vec_list) const;

  virtual void batch_evaluateVDL(const RefListWithHead<OrbitalSetT>& orbital_list,
                              const RefListWithHead<ParticleSystem>& particle_list,
                              int iat,
                              const RefList<OrbitalValues>& value_vec_list,
                              const RefList<OrbitalGradients>& psi_gradient_refs,
                              const RefList<OrbitalValues>& hess_vec_list) const;

  virtual void batch_evaluateVdlWithSpin(const RefListWithHead<OrbitalSetT>& orbital_list,
                                      const RefListWithHead<ParticleSystem>& particle_list,
                                      int iat,
                                      const RefList<OrbitalValues>& value_vec_list,
                                      const RefList<OrbitalGradients>& psi_gradient_refs,
                                      const RefList<OrbitalValues>& hess_vec_list,
                                      StagedMatrix<ComplexNum>& batch_spin_deriv) const;

  virtual void batch_evaluateVDLandDetRatioGrads(const RefListWithHead<OrbitalSetT>& orbital_list,
                                              const RefListWithHead<ParticleSystem>& particle_list,
                                              int iat,
                                              const std::vector<const ValueType*>& inverseRowPtrs,
                                              OffloadBatchVDLArray& batch_vdl_arr,
                                              std::vector<ValueType>& ratio_values,
                                              std::vector<SpatialDeriv>& particle_gradient) const;

  virtual void batch_evaluateVdlAndRatioGradsSpin(const RefListWithHead<OrbitalSetT>& orbital_list,
                                                      const RefListWithHead<ParticleSystem>& particle_list,
                                                      int iat,
                                                      const std::vector<const ValueType*>& inverseRowPtrs,
                                                      OffloadBatchVDLArray& batch_vdl_arr,
                                                      std::vector<ValueType>& ratio_values,
                                                      std::vector<SpatialDeriv>& particle_gradient,
                                                      std::vector<ValueType>& spin_gradient_out) const;

  virtual void evaluateVDH(const ParticleSystem& P,
                           int iat,
                           OrbitalValues& psi,
                           OrbitalGradients& grad_psi,
                           SecondDerivVector& hessians_out);

  virtual void evaluateVDHDH(const ParticleSystem& P,
                             int iat,
                             OrbitalValues& psi,
                             OrbitalGradients& grad_psi,
                             SecondDerivVector& hessians_out,
                             TripleDerivVector& third_derivs);

  virtual void evaluate_spin_derivative(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalValues& grad_psi);

  virtual void evaluateThirdOrderLogdet(const ParticleSystem& P, int first, int last, TripleDerivMatrix& third_logdet);

  virtual void evaluate_by_particle(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    ScalarMatrixT<ValueAtPrecision<float, ValueType>>& log_slater_value,
                                    GradientMatrixT<ValueAtPrecision<float, ValueType>>& grad_logdet,
                                    ScalarMatrixT<ValueAtPrecision<float, ValueType>>& laplacian_logdet);

  virtual void evaluate_by_particle(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    ScalarMatrixT<ValueAtPrecision<double, ValueType>>& log_slater_value,
                                    GradientMatrixT<ValueAtPrecision<double, ValueType>>& grad_logdet,
                                    ScalarMatrixT<ValueAtPrecision<double, ValueType>>& laplacian_logdet);

  virtual void evaluate_spin_logdet_untransposed(const ParticleSystem& P,
                                         int first,
                                         int last,
                                         OrbitalValueTable& log_slater_value,
                                         OrbitalGradTable& grad_logdet,
                                         OrbitalValueTable& laplacian_logdet,
                                         OrbitalValueTable& spin_deriv_logdet);

  virtual void batch_evaluate_untransposed(const RefListWithHead<OrbitalSetT>& orbital_list,
                                       const RefListWithHead<ParticleSystem>& particle_list,
                                       int first,
                                       int last,
                                       const RefList<OrbitalValueTable>& ln_det_list,
                                       const RefList<OrbitalGradTable>& grad_ln_det_list,
                                       const RefList<OrbitalValueTable>& hess_ln_det_list) const;

  virtual void evaluate_by_particle(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    OrbitalValueTable& log_slater_value,
                                    OrbitalGradTable& grad_logdet,
                                    SecondDerivMatrix& hess_logdet);

  virtual void evaluate_by_particle(const ParticleSystem& P,
                                    int first,
                                    int last,
                                    OrbitalValueTable& log_slater_value,
                                    OrbitalGradTable& grad_logdet,
                                    SecondDerivMatrix& hess_logdet,
                                    TripleDerivMatrix& third_logdet);

  virtual void evaluateSourceDerivatives(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  const ParticleSystem& emitter,
                                  int source_atom_index,
                                  OrbitalGradTable& orbital_grad_vec);

  virtual void evaluateSourceDerivatives(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  const ParticleSystem& emitter,
                                  int source_atom_index,
                                  OrbitalGradTable& src_grads,
                                  SecondDerivMatrix& src_hessians,
                                  OrbitalGradTable& src_lapl_grads);

  virtual void computeGradSourceRow(const ParticleSystem& P,
                                     int iel,
                                     const ParticleSystem& emitter,
                                     int source_atom_index,
                                     OrbitalGradients& orbital_grad_vec);


  virtual void evaluateStrainDeriv(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  const int mu,
                                  const int nu,
                                  OrbitalValueTable& strain_vals);

  virtual void evaluateStrainDeriv(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  const int mu,
                                  const int nu,
                                  OrbitalValueTable& strain_vals,
                                  OrbitalGradTable& strain_grads,
                                  OrbitalValueTable& strain_lapls);

  using StrainScalarMatrices = std::array<OrbitalValueTable, CORE_DIM * CORE_DIM>;
  using StrainGradientMatrices  = std::array<OrbitalGradTable, CORE_DIM * CORE_DIM>;

  virtual void evaluateStrainDerivAll(const ParticleSystem& P,
                                     int first,
                                     int last,
                                     StrainScalarMatrices& strain_vals,
                                     StrainGradientMatrices& strain_grads,
                                     StrainScalarMatrices& strain_lapls);

  virtual void registerResources(WorkspacePool& resource_bundle) const {}

  virtual void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<OrbitalSetT>& orbital_list) const {}

  virtual void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<OrbitalSetT>& orbital_list) const {}

  virtual PointVec fetch_kpoint(int orb) { return PointVec(); }

  [[noreturn]] virtual std::unique_ptr<OrbitalSetT> makeReplica() const;

  virtual void finishConstruction() {}

  virtual bool orbitalSetTransformable() { return true; }

  const std::string& displayName() const { return estimator_name_; }

  virtual std::string classIdentifier() const = 0;

protected:
  const std::string estimator_name_;
  const IndexInteger OrbitalSetExtent;
};

using ORBITALSet    = OrbitalSetT<MCTraits::BasePrecisionTypes::ValueType>;
using OrbitalSetPtr = ORBITALSet*;

}
#endif
