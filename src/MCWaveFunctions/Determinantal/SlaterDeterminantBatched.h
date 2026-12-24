

#ifndef SIMLIB_SLATERDETERMINANTBATCHED_H
#define SIMLIB_SLATERDETERMINANTBATCHED_H

#include "MCWaveFunctions/Determinantal/SlaterDeterminantBase.h"
#include "PsiTypes.hpp"
#include "type_traits/complex_support.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "MCWaveFunctions/Determinantal/SlaterMatrix.h"

namespace simlib
{

class TrialWFDerivEvaluator;

template<BackendKind PL, typename VT, typename FULL_VALUE>
class SlaterDeterminantBatched : public SlaterDeterminantBase
{
public:
  using WFT           = PsiTypes<VT, FULL_VALUE>;
  using NumScalar         = typename WFT::NumScalar;
  using PreciseValue = typename WFT::PreciseValue;
  using WaveAmplitude      = typename WFT::WaveAmplitude;
  using LogPsiValue      = typename WFT::LogPsiValue;
  using GradientVec          = typename WFT::GradientVec;
  using SecondDeriv          = typename WFT::SecondDeriv;
  using WorkFloat          = typename WFT::WorkFloat;
  using HighPrecGrad  = FixedVector<PreciseValue, DIM>;

  template<typename DT>
  using MirroredVector = Vector<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using MirroredMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using StagedMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  using MirroredVDLVector = SoaStorage<NumScalar, DIM + 2, PageLockedMappedAllocator<NumScalar>>;

  using OffloadBatchVDLArray = typename ORBITALSet::OffloadBatchVDLArray;

  SlaterDeterminantBatched(ORBITALSet& phi,
                          int first,
                          int last,
                          int delayed_update_depth                          = 1,
                          InverterKind inverter_kind = InverterKind::ON_DEVICE);

  SlaterDeterminantBatched(const SlaterDeterminantBatched& s)            = delete;
  SlaterDeterminantBatched& operator=(const SlaterDeterminantBatched& s) = delete;

  std::string classIdentifier() const override { return "DiracDeterminant"; }

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& active,
                           Vector<NumScalar>& logpsi_param_derivs,
                           Vector<NumScalar>& param_deriv_local_op) override;

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs) override;

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;

  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override;

  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;

  void batch_calcRatio(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values) const override;

  void computeRatios(const ProbeParticleSet& VP, std::vector<NumScalar>& ratio_values) override;

  void computeSpinorRatios(const ProbeParticleSet& VP,
                            const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                            std::vector<NumScalar>& ratio_values) override;

  void batch_computeRatios(const RefListWithHead<PsiPart>& component_ref_list,
                         const RefListWithHead<const ProbeParticleSet>& vp_group,
                         std::vector<std::vector<NumScalar>>& ratio_values) const override;

  void batch_computeSpinorRatios(const RefListWithHead<PsiPart>& component_ref_list,
                               const RefListWithHead<const ProbeParticleSet>& vp_group,
                               const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                               std::vector<std::vector<NumScalar>>& ratio_values) const override;

  void computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                   const TunableParamSet& optimizable_params,
                                   const std::vector<ValueType>& weight_values,
                                   const std::vector<ValueType>& coeff_ratio_vals,
                                   Vector<ValueType>& param_deriv_local_op) override;

  void computeWeightedSpinorDerivRatios(const ProbeParticleSet& VP,
                                         const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                         const TunableParamSet& optimizable_params,
                                         const std::vector<ValueType>& weight_values,
                                         const std::vector<ValueType>& coeff_ratio_vals,
                                         Vector<ValueType>& param_deriv_local_op) override;

  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, GradientVec& single_move_gradient) override;

  void batch_ratioAndGrad(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    int iat,
                    std::vector<WaveAmplitude>& ratio_values,
                    std::vector<GradientVec>& proposed_gradients) const override;

  void batch_ratioAndGradWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            std::vector<WaveAmplitude>& ratio_values,
                            std::vector<GradientVec>& proposed_gradients,
                            std::vector<ComplexNum>& spin_deriv_new) const override;

  WaveAmplitude ratioAndGradWithSpin(ParticleSystem& P, int iat, GradientVec& single_move_gradient, ComplexNum& spin_derivative) override;

  GradientVec computeGradient(ParticleSystem& P, int iat) override;

  void batch_computeGradient(const RefListWithHead<PsiPart>& component_ref_list,
                   const RefListWithHead<ParticleSystem>& particle_sets,
                   int iat,
                   std::vector<GradientVec>& grad_current) const override;

  GradientVec computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative) override;

  void batch_computeGradientWithSpin(const RefListWithHead<PsiPart>& component_ref_list,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           int iat,
                           std::vector<GradientVec>& grad_current,
                           std::vector<ComplexNum>& spin_deriv_current) const override;

  GradientVec computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int iat) override;

  GradientVec computeSourceGradient(ParticleSystem& P,
                      ParticleSystem& emitter,
                      int iat,
                      FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                      FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim) override;

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;

  void batch_commitOrRevertMove(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iat,
                            const std::vector<bool>& accepted_flags,
                            bool allow_delayed_update = false) const override;

  void finishUpdates() override;

  void batch_finishUpdates(const RefListWithHead<PsiPart>& component_ref_list) const override;

  void revertMove(int iat) override;

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override;

  void batch_computeLogValue(const RefListWithHead<PsiPart>& component_ref_list,
                      const RefListWithHead<ParticleSystem>& particle_sets,
                      const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                      const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list) const override;

  void rebuild_state(const ParticleSystem& P) override;

  void batch_rebuildState(const RefListWithHead<PsiPart>& component_ref_list,
                    const RefListWithHead<ParticleSystem>& particle_sets,
                    const std::vector<bool>& rebuild_state) const override;

  LogPsiValue computeLogGradLap(const ParticleSystem& P,
                      ParticleSystem::ParticleDerivVec& G,
                      ParticleSystem::ParticleSecondDeriv& L,
                      bool fullrecompute) override;

  void batch_computeLogGradLap(const RefListWithHead<PsiPart>& component_ref_list,
                     const RefListWithHead<ParticleSystem>& particle_sets,
                     const RefList<ParticleSystem::ParticleDerivVec>& grad_list,
                     const RefList<ParticleSystem::ParticleSecondDeriv>& lap_list,
                     bool fullrecompute) const override;

  void computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out) override;

  void registerResources(WorkspacePool& resource_bundle) const override;
  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;
  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PsiPart>& component_ref_list) const override;

  void registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const override;
  std::unique_ptr<SlaterDeterminantBase> copyStateFrom(ORBITALSet& phi) const override;

  void computeRatiosAllToOne(ParticleSystem& P, std::vector<NumScalar>& ratio_values) override;

  const auto& get_slater_inverse() const { return slaterInverse_; }

private:
  MirroredMatrix<NumScalar> slaterInverse_;
  MirroredVDLVector slaterMat_vdl;
  MirroredMatrix<NumScalar> slaterMat_scratch;
  Table2D<NumScalar> slaterMat_host;
  Table2D<GradientVec> gradMat;
  Table2D<NumScalar> laplacianMat;

  Table2D<GradientVec> grad_source_mat, grad_laplacian_source_mat;
  Table2D<SecondDeriv> hess_source_mat;

  Table2D<GradientVec> orb_alpha_inv, grad_orb_inv;
  Table2D<NumScalar> laplacian_orb_inv;
  Table2D<SecondDeriv> hess_orb_alpha_inv;

  MirroredVector<NumScalar> orbitalVec;
  Vector<NumScalar> orbitalVec_host_view;
  MirroredVector<GradientVec> gradVec;
  Vector<GradientVec> gradVec_host_view;
  MirroredVector<NumScalar> laplacianVec;
  Vector<NumScalar> laplacianVec_host_view;
  MirroredVector<NumScalar> spinDerivVec;
  Vector<NumScalar> spinDerivVec_host_view;

  WaveAmplitude moveRatio;

  struct SlaterDeterminantBatchedMultiWalkerResource;
  WorkspaceHandle<SlaterDeterminantBatchedMultiWalkerResource> batch_scratch_handle_;

  static SlaterDeterminantBatchedMultiWalkerResource& walker_resource(const RefListWithHead<PsiPart>& component_ref_list);

  void resize(int nel, int orbital_request);

  Vector<NumScalar, AlignedMappedAllocator<NumScalar>> scratch_;
  Vector<NumScalar, AlignedMappedAllocator<NumScalar>> row_copy_;

  void applyRowUpdate(int changedRow);

  RefListWithHead<ORBITALSet> orbital_set_refs(const RefListWithHead<PsiPart>& component_ref_list) const;

  void evaluate_spin_orbitals(const RefListWithHead<PsiPart>& component_ref_list,
                              const RefListWithHead<ParticleSystem>& particle_sets,
                              int iat,
                              StagedMatrix<ComplexNum>& spin_derivs) const;

  std::vector<const NumScalar*> device_grad_rows(int LocalRowIndex, const RefListWithHead<PsiPart>& component_ref_list) const;

  void stage_vdl_to_host(const RefListWithHead<PsiPart>& component_ref_list) const;

  static void stage_vdl_to_device(const RefListWithHead<PsiPart>& subset_wfc_list);

  static void store_move_ratios(const RefListWithHead<PsiPart>& component_ref_list,
                                const std::vector<NumScalar>& candidate_ratios,
                                std::vector<WaveAmplitude>& ratio_values);

  SlaterMatrix<PreciseValue> cpu_inverter_;

  void computeGradLap(ParticleSystem::ParticleDerivVec& G, ParticleSystem::ParticleSecondDeriv& L) const;

  void computeInverse(const MirroredMatrix<NumScalar>& slaterMat, MirroredMatrix<NumScalar>& detInverse);

  static void batch_computeInverse(const RefListWithHead<PsiPart>& component_ref_list,
                            const RefList<const MirroredMatrix<NumScalar>>& src_mat_list,
                            const RefList<MirroredMatrix<NumScalar>>& inverse_out_refs);

  void resizeIonDerivScratch();

  const int delay_rank_;

  const InverterKind inverter_kind_;

  WallTimer &DeviceToHostTimer, &HostToDeviceTimer;
};

extern template class SlaterDeterminantBatched<BackendKind::OPENMP_OFFLOAD,
                                              MCTraits::ValueType,
                                              MCTraits::FullTypes::ValueType>;
extern template class SlaterDeterminantBatched<BackendKind::CUDA, MCTraits::ValueType, MCTraits::FullTypes::ValueType>;


}
#endif
