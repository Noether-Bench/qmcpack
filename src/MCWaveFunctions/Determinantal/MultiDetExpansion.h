

#ifndef SIMLIB_MULTIDETEXPANSION_H
#define SIMLIB_MULTIDETEXPANSION_H
#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include "MCWaveFunctions/Determinantal/occ_config.h"
#include "MCWaveFunctions/Determinantal/LuDetWorkspace.h"
#include "Transport/MpiContext.h"
#include "MathKernels/InvDetKernels.h"
#include "WorkspacePool.h"

namespace simlib
{
class MultiDetExpansion : public MCTraits
{
public:
  using LogPsiValue     = std::complex<FullTypes::WorkFloatType>;
  using WaveAmplitude     = FullTypes::ValueType;
  using StateBufferType = ParticleSystem::SampleConfig_t::WfStorage_t;

  enum
  {
    SINGLE_MOVE_RATIO,
    SINGLE_MOVE_FULL,
    SINGLE_MOVE_PARTIAL,
    WHOLE_WALKER,
    ALL_WALKERS
  };

  template<typename DT>
  using DeviceVector = Vector<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using PageableDeviceVector = Vector<DT, AlignedMappedAllocator<DT>>;
  template<typename DT>
  using StagedMatrix = Table2D<DT, PageLockedMappedAllocator<DT>>;
  template<typename DT>
  using PageableDeviceMatrix = Table2D<DT, AlignedMappedAllocator<DT>>;

  using OrbitalValues = ORBITALSet::OrbitalValues;
  using OrbitalValueTable = ORBITALSet::OrbitalValueTable;

  struct MultiDetBatchResource : public ReusableObject
  {
    MultiDetBatchResource() : ReusableObject("MultiDetExpansion") {}
    MultiDetBatchResource(const MultiDetBatchResource&) : MultiDetBatchResource() {}

    std::unique_ptr<ReusableObject> makeReplica() const override
    { return std::make_unique<MultiDetBatchResource>(*this); }

    void ensureBatchCapacity(size_t nw)
    {
      if (!(nw > zero_vec.size())) {
        zero_vec.resize(nw);
        one_vec.resize(nw);
        minus_one_vec.resize(nw);
      } else {
        zero_vec.resize(nw);
        one_vec.resize(nw);
        minus_one_vec.resize(nw);
        std::fill_n(zero_vec.data(), nw, 0);
        std::fill_n(one_vec.data(), nw, 1);
        std::fill_n(minus_one_vec.data(), nw, -1);
        zero_vec.syncToDevice();
        one_vec.syncToDevice();
        minus_one_vec.syncToDevice();
      }
    }

    DeviceVector<ValueType> zero_vec;
    DeviceVector<ValueType> one_vec;
    DeviceVector<ValueType> minus_one_vec;

    DeviceVector<ValueType*> update_scratch_a_deviceptr_list;
    DeviceVector<ValueType*> update_scratch_b_deviceptr_list;
    DeviceVector<ValueType*> orbital_values_temp_deviceptr_list;
    DeviceVector<ValueType*> inverse_temp_deviceptr_list;
    DeviceVector<ValueType*> grad_inverse_deviceptr_list;

    DeviceVector<ValueType*> orbital_values_deviceptr_list;
    DeviceVector<SpatialDeriv*> grad_vec_deviceptr_list;
    DeviceVector<ValueType*> transposed_deviceptr_list;
    DeviceVector<ValueType*> value_matrix_deviceptr_list;
    DeviceVector<ValueType*> inverse_deviceptr_list;
    DeviceVector<SpatialDeriv*> grad_matrix_deviceptr_list;

    DeviceVector<ValueType*> orb_mat_inv_deviceptr_list;
    DeviceVector<ValueType*> orb_mat_deviceptr_list;
    DeviceVector<ValueType*> pair_table_deviceptr_list;
    DeviceVector<ValueType*> ratio_out_deviceptr_list;

    DeviceVector<ValueType> moveRatio_list;
    DeviceVector<ValueType> pivot_scale_list;

    DeviceVector<ValueType> ref_det_grad_list;
    DeviceVector<SpatialDeriv> refRatioGrad_list;
  };

  MultiDetExpansion(std::unique_ptr<ORBITALSet>&& spos, bool spinor_flag, int first, int nel);

  ~MultiDetExpansion();

  MultiDetExpansion(const MultiDetExpansion& s);

  MultiDetExpansion& operator=(const MultiDetExpansion& s) = delete;

  std::unique_ptr<ORBITALSet> cloneOrbitalSet() const;

  OrbitalSetPtr getOrbitalSetRef() { return Phi.get(); };

  inline bool hasOptimizableOrbitals() const { return Phi->hasOptimizableOrbitals(); }

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) { Phi->gatherOptimizableRefs(optim_object_refs); }

  inline void syncVariableIndices(const TunableParamSet& active)
  {
    if (Phi->hasOptimizableOrbitals())
      Phi->syncVariableIndices(active);
  }

  void defineOptParams(const std::vector<size_t>& coef_to_node);
  int tally_occupancies(const DeviceVector<int>& data, const size_t nel, const size_t nmo, std::vector<int>& occupancy_out);

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& optimizable_params,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op,
                           const MultiDetExpansion& pseudo_down,
                           const ValueType& waveValueNow,
                           const std::vector<ValueType>& Amplitude,
                           const std::vector<size_t>& coeff_to_up_det,
                           const std::vector<size_t>& coeff_to_dn_det);

  void collectOptimizerDerivsWF(ParticleSystem& P,
                             const TunableParamSet& optimizable_params,
                             Vector<ValueType>& logpsi_param_derivs,
                             const MultiDetExpansion& pseudo_down,
                             const WaveAmplitude& waveValueNow,
                             const std::vector<ValueType>& Amplitude,
                             const std::vector<size_t>& coeff_to_up_det,
                             const std::vector<size_t>& coeff_to_dn_det);


  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf);

  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false);

  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf);

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false);

  void revertMove(int iat);

  static void batch_commitOrRevertMove(const RefListWithHead<MultiDetExpansion>& component_ref_list,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   int iat,
                                   const std::vector<bool>& accepted_flags);

  void registerResources(WorkspacePool& resource_bundle) const;
  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<MultiDetExpansion>& component_ref_list) const;
  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<MultiDetExpansion>& component_ref_list) const;
  void registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const;


  void sortAndTabulateDets(const int base_det_id,
                     const std::vector<occ_config>& input_configs,
                     const std::vector<size_t>& config_node_unsorted,
                     std::vector<size_t>& config_node_sorted);

  void computeDetsForParticleMove(const ParticleSystem& P, int iat, int refParticleIndex = -1);
  void static batch_computeDetsForParticleMove(const RefListWithHead<MultiDetExpansion>& spin_block_list,
                                         const RefListWithHead<ParticleSystem>& particle_list,
                                         int iat);

  void computeDetsAndGradsForParticleMove(const ParticleSystem& P, int iat);
  void static batch_computeDetsAndGradsForParticleMove(const RefListWithHead<MultiDetExpansion>& spin_block_list,
                                                 const RefListWithHead<ParticleSystem>& particle_list,
                                                 int iat,
                                                 PageableDeviceMatrix<ValueType>& batch_grads);
  void computeDetsAndGradsForParticleMoveWithSpin(const ParticleSystem& P, int iat);


  void computeGrads(ParticleSystem& P, int iat);
  void static batch_computeGrads(const RefListWithHead<MultiDetExpansion>& spin_block_list,
                               const RefListWithHead<ParticleSystem>& particle_list,
                               int iat,
                               PageableDeviceMatrix<ValueType>& batch_grads);
  void computeGradsWithSpin(ParticleSystem& P, int iat);

  void refreshForWalkerMove(const ParticleSystem& P, bool recomputeAll = true);
  void refreshForWalkerMoveWithSpin(const ParticleSystem& P, bool recomputeAll = true);

  inline int getDetCount() const { return expansionConfigs->size(); }
  inline int getParticleCount() const { return ParticleCount; }
  inline int getFirstElecIndex() const { return StartSlot; }
  inline int getOrbitalTotal() const { return OrbitalTotal; }
  inline int getNdetPerExcitLevel(int i) const { return (*dets_per_rank_)[i]; }
  inline int getMaxExcitLevel() const { return dets_per_rank_->size() - 1; }

  const DeviceVector<WorkFloatType>& getDetSignList() const { return *DetSignList; }
  const DeviceVector<int>& getDetRecords() const { return *detTable; }


  const DeviceVector<ValueType>& getRefRatios() const { return base_det_ratios_; }
  const DeviceVector<ValueType>& getNewBaseDetRatios() const { return new_base_det_ratios_; }
  const Table2D<SpatialDeriv>& getGradRatios() const { return particle_gradient; }
  const Table2D<SpatialDeriv>& getNewGradRatios() const { return new_grad_ratios; }
  const Table2D<ValueType>& getLaplRatios() const { return lapl_ratios; }
  const Table2D<ValueType>& getNewLaplRatios() const { return new_lapl_ratios; }
  const Table2D<ValueType>& getSpinRatios() const { return spin_gradient_out; }
  const Table2D<ValueType>& getNewSpinRatios() const { return new_spin_ratios; }

  WaveAmplitude getCurrentRatio() const { return static_cast<WaveAmplitude>(moveRatio); }
  LogPsiValue getBaseLogPsi() const { return base_log_psi_; }

private:
  /// excitation list, occupied/unoccupied index table and signs of the determinants in a group
  struct ExcitationTables
  {
    const DeviceVector<int>& data;
    const DeviceVector<int>& packed_records;
    const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs;
    const DeviceVector<WorkFloatType>& sign;
  };

  void batch_rankOneColUpdate(MultiDetBatchResource& batch_resource,
                              const int move_col,
                              const size_t orbMatInv_rows,
                              const DeviceVector<ValueType>& pivot_scale_list,
                              const DeviceVector<ValueType*>& orbital_values_deviceptr_list,
                              const DeviceVector<ValueType*>& inverse_deviceptr_list) const;

  void batch_refreshRatios_generic(const int excitation_order,
                               const size_t det_base_index,
                               const size_t excit_data_base,
                               LuDetWorkspace<ValueType>& det_evaluator,
                               const DeviceVector<int>& data,
                               const DeviceVector<WorkFloatType>& sign,
                               const RefList<StagedMatrix<ValueType>>& pair_table_list,
                               const RefList<DeviceVector<ValueType>>& ratio_vec_list) const;

  void batch_refreshRatios_det0(const DeviceVector<ValueType*>& ratio_out_deviceptr_list,
                                const DeviceVector<ValueType>& ref_det_list) const;

  template<unsigned EXCITATION_DEPTH>
  void batch_refreshRatios(const DeviceVector<ValueType*>& ratio_out_deviceptr_list,
                           const DeviceVector<ValueType*>& pair_table_deviceptr_list,
                           const size_t pair_table_width,
                           const DeviceVector<int>& packed_records,
                           const size_t det_base_index,
                           const size_t record_base) const;

  void batch_fillTableMatrix_evalRatios_impl(MultiDetBatchResource& batch_resource,
                                                int ref,
                                                const DeviceVector<ValueType>& ref_det_list,
                                                const RefList<StagedMatrix<ValueType>>& orb_mat_inv_list,
                                                const RefList<StagedMatrix<ValueType>>& trial_wf_list,
                                                const ExcitationTables& excitations,
                                                const RefList<StagedMatrix<ValueType>>& pair_table_list,
                                                const RefList<DeviceVector<ValueType>>& ratio_vec_list);

  void fillTableMatrix_evalRatios_impl(int ref,
                                             ValueType refDet,
                                             ValueType* restrict ratio_values,
                                             const StagedMatrix<ValueType>& inverse_vec,
                                             const StagedMatrix<ValueType>& psi,
                                             StagedMatrix<ValueType>& pair_ratio_matrix,
                                             const DeviceVector<int>& data,
                                             const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
                                             const DeviceVector<WorkFloatType>& sign);

  void fillTableMatrix_evalRatios(int ref,
                                        const StagedMatrix<ValueType>& inverse_vec,
                                        const StagedMatrix<ValueType>& psi,
                                        const DeviceVector<int>& data,
                                        const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
                                        const DeviceVector<WorkFloatType>& sign,
                                        StagedMatrix<ValueType>& pair_ratio_matrix,
                                        DeviceVector<ValueType>& ratio_values);

  void batch_fillTableMatrix_evalRatios(MultiDetBatchResource& batch_resource,
                                           int ref,
                                           const DeviceVector<ValueType>& ref_det_list,
                                           const RefList<StagedMatrix<ValueType>>& orb_mat_inv_list,
                                           const RefList<StagedMatrix<ValueType>>& trial_wf_list,
                                           const ExcitationTables& excitations,
                                           const RefList<StagedMatrix<ValueType>>& pair_table_list,
                                           const RefList<DeviceVector<ValueType>>& ratio_vec_list);

  void fillTableMatrix_evalGradRatios(int ref,
                                            const StagedMatrix<ValueType>& inverse_vec,
                                            const StagedMatrix<ValueType>& psi,
                                            const DeviceVector<int>& data,
                                            const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
                                            const DeviceVector<WorkFloatType>& sign,
                                            const ValueType& ref_det_grad,
                                            StagedMatrix<ValueType>& pair_ratio_matrix,
                                            int dx,
                                            int iat,
                                            Table2D<SpatialDeriv>& particle_gradient);

  void batch_fillTableMatrix_evalGradRatios(MultiDetBatchResource& batch_resource,
                                               int ref,
                                               int iat,
                                               int dx,
                                               int getDetCount,
                                               const DeviceVector<ValueType>& ref_det_grad_list,
                                               const RefList<StagedMatrix<ValueType>>& orb_mat_inv_list,
                                               const RefList<StagedMatrix<ValueType>>& trial_wf_list,
                                               const ExcitationTables& excitations,
                                               const RefList<DeviceVector<ValueType>>& Scratch_list,
                                               const RefList<StagedMatrix<ValueType>>& pair_table_list,
                                               PageableDeviceMatrix<ValueType>& batch_grads);

  void fillTableMatrix_evalOneParticleRatios(
      int ref,
      const StagedMatrix<ValueType>& inverse_vec,
      const StagedMatrix<ValueType>& psi,
      const DeviceVector<int>& data,
      const SoaStorage<int, 2, PageLockedMappedAllocator<int>>& index_pairs,
      const DeviceVector<WorkFloatType>& sign,
      StagedMatrix<ValueType>& pair_ratio_matrix,
      int iat,
      Table2D<ValueType>& ratio_values);

  void resize();

  const std::string impl_type_name_ = "MultiDetExpansion";

  int ScopeMode;

  WallTimer &matrix_invert_timer, &fillTable_timer, &tableToRatios_timer, &walker_eval_timer, &evalOrbVal_timer,
      &evalOrbVdl_timer;
  WallTimer &inverse_update_timer, &evalRatios_timer, &evalGradRatios_timer, &refreshRatios_timer;
  WallTimer &detRatioParticleMove_timer, &computeDetsAndGradsForParticleMove_timer, &computeGrads_timer;
  WallTimer &device_timer, &toDevice_timer, &toHost_timer;

  std::vector<std::vector<int>> index_to_elecs;

  const std::unique_ptr<ORBITALSet> Phi;
  const int OrbitalTotal;
  const int StartSlot;
  const int ParticleCount;
  const int EndSlot;
  std::shared_ptr<std::vector<occ_config>> expansionConfigs;
  static constexpr int BaseDetIndex = 0;
  std::shared_ptr<DeviceVector<size_t>> base_det_occup;
  const bool spinor_mode_;

  StagedMatrix<ValueType> slaterMat, TransOrbMat;
  StagedMatrix<ValueType> detInverse, orbMatInv_temp;
  StagedMatrix<SpatialDeriv> gradMat;
  StagedMatrix<ValueType> grad_inverse;
  StagedMatrix<ValueType> laplacianMat;
  OrbitalValueTable spin_matrix;

  DeviceVector<ValueType> orbitalVec, orbVal_temp;
  DeviceVector<SpatialDeriv> gradVec;
  DeviceVector<ValueType> laplacianVec;
  DeviceVector<ValueType> update_scratch_a, scratchRow;
  OrbitalValues spinDerivVec;

  StagedMatrix<ValueType> pair_ratio_matrix;

  DeviceVector<ValueType> InvertScratch;
  Vector<IndexInteger> LuPivots;

  ValueType* GradRatiosBegin;
  ValueType* GradRatiosEnd;
  ValueType* GradMatrixBegin;
  ValueType* GradMatrixEnd;

  DeviceVector<ValueType> base_det_ratios_;
  DeviceVector<ValueType> new_base_det_ratios_;
  ValueType moveRatio;
  LogPsiValue base_log_psi_;
  Table2D<SpatialDeriv> particle_gradient, new_grad_ratios;
  Table2D<ValueType> lapl_ratios, new_lapl_ratios;
  Table2D<ValueType> spin_gradient_out, new_spin_ratios;


  std::shared_ptr<DeviceVector<int>> detTable;
  std::shared_ptr<DeviceVector<int>> packedRecords;
  std::shared_ptr<SoaStorage<int, 2, PageLockedMappedAllocator<int>>> excitPairs;
  std::shared_ptr<DeviceVector<WorkFloatType>> DetSignList;
  std::shared_ptr<std::vector<int>> dets_per_rank_;
  LuDetWorkspace<ValueType> small_det_evaluator_;

  static constexpr size_t SmallDetLimit = 5;

  WorkspaceHandle<MultiDetBatchResource> batch_scratch_handle_;
};


}
#endif
