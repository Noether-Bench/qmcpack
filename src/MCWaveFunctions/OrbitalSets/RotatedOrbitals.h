#ifndef SIMLIB_ORBITAL_ROTATION_H
#define SIMLIB_ORBITAL_ROTATION_H

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"


namespace simlib
{
class RotatedOrbitals;
namespace test_hooks
{
const TunableParamSet& fetchOptVariables(RotatedOrbitals& rot);
const std::vector<MCTraits::ValueType>& fetchFullOptValues(RotatedOrbitals& rot);
}

class RotatedOrbitals : public ORBITALSet, public TunableObject
{
public:
  RotatedOrbitals(const std::string& buffer_label, std::unique_ptr<ORBITALSet>&& spos);
  ~RotatedOrbitals() override;

  bool hasOptimizableOrbitals() const override { return true; }
  bool supportsIonDerivs() const override { return base_orbitals_->supportsIonDerivs(); }
  std::string classIdentifier() const override { return "RotatedOrbitals"; }
  bool supportsDeviceOffload() const override { return base_orbitals_->supportsDeviceOffload(); }

  using RotationPairList = std::vector<std::pair<int, int>>;

  RotationPairList active_rotation_pairs_;

  RotationPairList full_rotation_pairs_;

  static void fillSkewMatrix(const RotationPairList& rot_pairs,
                                           const std::vector<ValueType>& param,
                                           OrbitalValueTable& rot_unitary);

  static void readParamsFromSkew(const RotationPairList& rot_pairs,
                                                   const OrbitalValueTable& rot_unitary,
                                                   std::vector<ValueType>& param);

  void apply_active_params(const std::vector<ValueType>& param, bool reuse_saved_copy);

  void composeRotationDelta(const std::vector<ValueType>& step_params,
                          const std::vector<ValueType>& prior_params,
                          std::vector<ValueType>& updated_params);

  static void deriveUpdatedParams(const std::vector<ValueType>& step_params,
                                     const std::vector<ValueType>& prior_params,
                                     const RotationPairList& optimized_rot_pairs,
                                     const RotationPairList& full_rot_pairs,
                                     std::vector<ValueType>& updated_params,
                                     OrbitalValueTable& updated_unitary);

  void applyFullParamSet(const std::vector<ValueType>& full_rot_values, bool reuse_saved_copy);

  static void matrix_exp_skew(OrbitalValueTable& mat);

  static void log_skew_matrix(const OrbitalValueTable& mat, OrbitalValueTable& output);

  std::unique_ptr<ORBITALSet> base_orbitals_;

  void storeRotationValues(const std::vector<WorkFloatType>& input_values);

  size_t major_electron_count_;

  std::unique_ptr<ORBITALSet> makeReplica() const override;

  ParticleSystem::ParticleDerivVec myGradTmp, myGradJastrow;
  ParticleSystem::ParticleSecondDeriv myLaplTmp, myLaplJastrow;

  OrbitalValueTable JastrowWeighted;
  OrbitalValueTable rotated_inverse;
  OrbitalValueTable orb_values_all;
  OrbitalGradTable orb_gradients_all;
  OrbitalValueTable orb_laplacians_all;


  void defineOptParams(size_t nel);

  void defineOptParams(const RotationPairList& active_rot_list, const RotationPairList& full_rot_list);


  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& optimizable_params,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op,
                           const int& StartSlot,
                           const int& EndSlot) override;

  void collectOptimizerDerivsWF(ParticleSystem& P,
                             const TunableParamSet& optimizable_params,
                             Vector<ValueType>& logpsi_param_derivs,
                             int StartSlot,
                             int EndSlot) override;

  void collectOptimizerDerivs(ParticleSystem& P,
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
                           const std::vector<std::vector<int>>& index_to_elecs) override;

  void collectOptimizerDerivsWF(ParticleSystem& P,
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
                             const std::vector<std::vector<int>>& index_to_elecs) override;

  /// values and tables of one channel (up or down)
  struct SpinDetTables
  {
    const OrbitalValues& values;
    const OrbitalGradTable& grad_mat;
    const OrbitalValueTable& lapl_mat;
    const OrbitalValueTable& slater;
    const OrbitalValueTable& slater_inv;
  };

  void evalDerivsWithTable(Vector<ValueType>& logpsi_param_derivs,
                         Vector<ValueType>& param_deriv_local_op,
                         const ParticleSystem::ParticleSecondDeriv& myLaplJastrow,
                         const ParticleSystem::ParticleDerivVec& myGradJastrow,
                         const size_t nel,
                         const size_t nmo,
                         const ValueType& waveValueNow,
                         const std::vector<WorkFloatType>& Amplitude,
                         const std::vector<size_t>& coeff_to_up_det,
                         const std::vector<size_t>& coeff_to_dn_det,
                         const SpinDetTables& spin_up,
                         const SpinDetTables& spin_dn,
                         const OrbitalGradTable& Basis_gradients,
                         const OrbitalValueTable& orbital_lapl_mat,
                         const std::vector<int>& packedList_up,
                         const size_t N1,
                         const size_t N2,
                         const size_t NP1,
                         const size_t NP2,
                         const std::vector<std::vector<int>>& index_to_elecs);

  void evalLogDerivsWithTable(Vector<ValueType>& logpsi_param_derivs,
                           const size_t nel,
                           const size_t nmo,
                           const ValueType& waveValueNow,
                           const std::vector<WorkFloatType>& Amplitude,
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

  void registerVariablesExclusive(TunableParamSet& active) override
  {
    if (myParams.size())
      active.mergeFrom(myParams);
  }

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override { optim_object_refs.push_back(*this); }

  void syncVariableIndices(const TunableParamSet& active) override { myParams.resolveSlot(active); }

  void applyParamValuesExclusive(const TunableParamSet& active) override;

  void saveOptParams(h5io_store& output_archive) override;

  void restoreOptParams(h5io_store& hin) override;


  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi) override
  {
    assert(psi.size() <= OrbitalSetExtent);
    base_orbitals_->evaluateValuesOnly(P, iat, psi);
  }

  void evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) override
  {
    assert(psi.size() <= OrbitalSetExtent);
    base_orbitals_->evaluateVdl(P, iat, psi, grad_psi, laplacian_psi);
  }

  void evaluateVDL_spin(const ParticleSystem& P,
                        int iat,
                        OrbitalValues& psi,
                        OrbitalGradients& grad_psi,
                        OrbitalValues& laplacian_psi,
                        OrbitalValues& spin_grad_psi) override
  {
    assert(psi.size() <= OrbitalSetExtent);
    base_orbitals_->evaluateVDL_spin(P, iat, psi, grad_psi, laplacian_psi, spin_grad_psi);
  }

  void computeDetRatios(const ProbeParticleSet& VP,
                         OrbitalValues& psi,
                         const OrbitalValues& inverse_vec,
                         std::vector<ValueType>& ratio_values) override
  { base_orbitals_->computeDetRatios(VP, psi, inverse_vec, ratio_values); }

  void validateState() const override { base_orbitals_->validateState(); }

  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   const std::vector<ValueType>& coeff_ratio_vals,
                                   Vector<ValueType>& param_deriv_local_op,
                                   int StartSlot,
                                   int EndSlot) override;

  void evaluateVDH(const ParticleSystem& P,
                   int iat,
                   OrbitalValues& psi,
                   OrbitalGradients& grad_psi,
                   SecondDerivVector& hessians_out) override
  {
    assert(psi.size() <= OrbitalSetExtent);
    base_orbitals_->evaluateVDH(P, iat, psi, grad_psi, hessians_out);
  }

  void evaluateVDHDH(const ParticleSystem& P,
                     int iat,
                     OrbitalValues& psi,
                     OrbitalGradients& grad_psi,
                     SecondDerivVector& hessians_out,
                     TripleDerivVector& third_derivs) override
  { base_orbitals_->evaluateVDHDH(P, iat, psi, grad_psi, hessians_out, third_derivs); }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) override
  { base_orbitals_->evaluate_by_particle(P, first, last, log_slater_value, grad_logdet, laplacian_logdet); }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& hess_logdet) override
  { base_orbitals_->evaluate_by_particle(P, first, last, log_slater_value, grad_logdet, hess_logdet); }

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& hess_logdet,
                            TripleDerivMatrix& third_logdet) override
  { base_orbitals_->evaluate_by_particle(P, first, last, log_slater_value, grad_logdet, hess_logdet, third_logdet); }

  void evaluate_spin_derivative(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalValues& spin_grad_psi) override
  { base_orbitals_->evaluate_spin_derivative(P, iat, psi, spin_grad_psi); }

  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& src_grads) override
  { base_orbitals_->evaluateSourceDerivatives(P, first, last, emitter, source_atom_index, src_grads); }

  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& src_grads,
                          SecondDerivMatrix& src_hessians,
                          OrbitalGradTable& src_lapl_grads) override
  { base_orbitals_->evaluateSourceDerivatives(P, first, last, emitter, source_atom_index, src_grads, src_hessians, src_lapl_grads); }


  void batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                            const RefListWithHead<const ProbeParticleSet>& vp_group,
                            const RefList<OrbitalValues>& trial_wf_list,
                            const std::vector<const ValueType*>& inverseRowPtrs,
                            std::vector<std::vector<ValueType>>& ratio_vec_list) const override;

  void batch_evaluateValue(const RefListWithHead<ORBITALSet>& orbital_list,
                        const RefListWithHead<ParticleSystem>& particle_list,
                        int iat,
                        const RefList<OrbitalValues>& value_vec_list) const override;

  void batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orbital_list,
                      const RefListWithHead<ParticleSystem>& particle_list,
                      int iat,
                      const RefList<OrbitalValues>& value_vec_list,
                      const RefList<OrbitalGradients>& psi_gradient_refs,
                      const RefList<OrbitalValues>& hess_vec_list) const override;

  void batch_evaluateVdlWithSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                              const RefListWithHead<ParticleSystem>& particle_list,
                              int iat,
                              const RefList<OrbitalValues>& value_vec_list,
                              const RefList<OrbitalGradients>& psi_gradient_refs,
                              const RefList<OrbitalValues>& hess_vec_list,
                              StagedMatrix<ComplexNum>& batch_spin_deriv) const override;

  void batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                      const RefListWithHead<ParticleSystem>& particle_list,
                                      int iat,
                                      const std::vector<const ValueType*>& inverseRowPtrs,
                                      OffloadBatchVDLArray& batch_vdl_arr,
                                      std::vector<ValueType>& ratio_values,
                                      std::vector<SpatialDeriv>& particle_gradient) const override;

  void batch_evaluateVdlAndRatioGradsSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                                              const RefListWithHead<ParticleSystem>& particle_list,
                                              int iat,
                                              const std::vector<const ValueType*>& inverseRowPtrs,
                                              OffloadBatchVDLArray& batch_vdl_arr,
                                              std::vector<ValueType>& ratio_values,
                                              std::vector<SpatialDeriv>& particle_gradient,
                                              std::vector<ValueType>& spin_gradient_out) const override;

  void batch_evaluate_untransposed(const RefListWithHead<ORBITALSet>& orbital_list,
                               const RefListWithHead<ParticleSystem>& particle_list,
                               int first,
                               int last,
                               const RefList<OrbitalValueTable>& ln_det_list,
                               const RefList<OrbitalGradTable>& grad_ln_det_list,
                               const RefList<OrbitalValueTable>& hess_ln_det_list) const override;

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override;

private:
  bool coeffs_given_;
  std::vector<ValueType> coeff_list_;

  std::vector<ValueType> fullOptValues_;

  WallTimer& rotate_orbitals_timer_;

  static RefListWithHead<ORBITALSet> gatherOrbitalRefs(const RefListWithHead<ORBITALSet>& orbital_list);

  friend const TunableParamSet& test_hooks::fetchOptVariables(RotatedOrbitals& rot);
  friend const std::vector<ValueType>& test_hooks::fetchFullOptValues(RotatedOrbitals& rot);
};


}

#endif
