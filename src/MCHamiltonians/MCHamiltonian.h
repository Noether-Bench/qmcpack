

#ifndef SIMLIB_HAMILTONIAN_H
#define SIMLIB_HAMILTONIAN_H

#include <string_view>

#include <WorkspaceHandle.h>

#include "MCHamiltonians/AngMomSqPotential.h"
#include "ConfigDefs.h"
#include "MCDrivers/Population/WalkerSlots.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include "MiscTools/ReusableObject.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"

namespace simlib
{
class WalkerPopulation;
class HamiltonianBuilder;

class MCHamiltonian
{
  friend class HamiltonianBuilder;

public:
  using Result_t         = HamiltonianTerm::Result_t;
  using PointVec          = HamiltonianTerm::PointVec;
  using SpatialTensor       = HamiltonianTerm::SpatialTensor;
  using WorkFloatType         = HamiltonianTerm::WorkFloatType;
  using ValueType        = HamiltonianTerm::ValueType;
  using FullReal = MCTraits::FullReal;
  using PropertyRecord  = HamiltonianTerm::PropertyRecord;
  using PooledValues       = HamiltonianTerm::PooledValues;
  using SampleConfig_t         = HamiltonianTerm::SampleConfig_t;
  using WP               = WalkerSlots::SlotIndex;
  using OrbitalValueTable      = ORBITALSet::OrbitalValueTable;
  using OrbitalGradTable       = ORBITALSet::OrbitalGradTable;
  enum
  {
    DIM = CORE_DIM
  };

  MCHamiltonian(const std::string& attribute_name = "old_phase");

  ~MCHamiltonian();

  void insertOperator(std::unique_ptr<HamiltonianTerm>&& h, const std::string& attribute_name, bool physical_flag = true);

  void recordOperatorKind(const std::string& name, const std::string& type);

  const std::string& lookupOperatorKind(const std::string& name);

  inline int size() const { return H.size(); }

  inline int element_total() const { return H.size() + extra_ops.size(); }

  HamiltonianTerm* componentAt(int i) const { return H[i].get(); }

  RefList<HamiltonianTerm> gatherTrialWFDependentOps();



  int declareObservableSlots(ParticleSystem& P);

  void declareObservables(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const;
  void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const;

  static void batch_registerKineticProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe);
  static void batch_registerLocalEnergyProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe);
  static void batch_registerLocalPotentialProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe);
  static void batch_registerLocalIonPotentialProbe(MCHamiltonian& ham_head, ValueHookVector<WorkFloatType> probe);

  void notifyOperatorsOfProbe();

  inline bool hasNonlocalPotential() const { return holdsPhysicalNLPP_; }
  template<class IT, typename = std::enable_if_t<std::is_same<std::add_pointer<FullReal>::type, IT>::value>>
  inline void loadProperty(IT first)
  {
    if (ObservableSet.size() == 0)
      return;
    copy(first + propertyOffset, first + propertyOffset + ObservableSet.size(), ObservableSet.begin());
  }
  inline int firstObservableIndex() const { return propertyOffset; }
  inline int observableCount() const { return ObservableSet.size(); }
  inline int termCount() const { return collectCount; }
  inline WorkFloatType fetchObservable(int i) const { return ObservableSet.Entries[i]; }
  inline int fetchObservable(std::string ObsLabel) const
  {
    int hit_index(-1);
    for (int io = 0; io < ObservableSet.size(); io++)
    {
      if (ObservableSet.Labels[io] == ObsLabel)
        return io;
    }
    return hit_index;
  }
  inline std::string observableLabelAt(int i) const { return ObservableSet.Labels[i]; }
  template<class IT, typename = std::enable_if_t<std::is_same<std::add_pointer<FullReal>::type, IT>::value>>
  inline void storeProperty(IT first)
  {
    first[WP::LOCAL_POTENTIAL_PROP] = LocalEnergy - KineticTerm;
    copy(ObservableSet.begin(), ObservableSet.end(), first + propertyOffset);
  }

  void refreshSource(ParticleSystem& s);

  inline FullReal getCurrentEnergy() { return LocalEnergy; }
  inline FullReal getPotentialTerm() { return LocalEnergy - KineticTerm; }
  inline FullReal getKineticTerm() { return KineticTerm; }
  void evaluateExtraOps(TrialWF& psi, ParticleSystem& P);
  void evaluateExtraOps(TrialWF& psi, ParticleSystem& P, SampleConfig_t& TrackedWalker);
  void evaluateExtraOps(TrialWF& psi,
                    ParticleSystem& P,
                    SampleConfig_t& TrackedWalker,
                    bool eval_properties,
                    bool eval_collects);
  void handleRejectedMove(ParticleSystem& P, SampleConfig_t& TrackedWalker);

  inline void assignPrimaryMode(bool primary_flag)
  {
    for (int i = 0; i < H.size(); i++)
      H[i]->getUpdateBits().set(HamiltonianTerm::BASE_MODE, primary_flag);
  }

  FullReal tally_walker_energies(TrialWF& psi, ParticleSystem& P);

  FullReal evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P);
  static std::vector<MCHamiltonian::FullReal> batch_evaluate(
      const RefListWithHead<MCHamiltonian>& ham_batch,
      const RefListWithHead<TrialWF>& wavefunction_batch,
      const RefListWithHead<ParticleSystem>& particle_sets);

  FullReal evaluateWithTmoves(TrialWF& psi, ParticleSystem& P);

  static std::vector<MCHamiltonian::FullReal> batch_evaluateWithTmoves(
      const RefListWithHead<MCHamiltonian>& ham_batch,
      const RefListWithHead<TrialWF>& wavefunction_batch,
      const RefListWithHead<ParticleSystem>& particle_sets);


  FullReal evaluateValueWithParamDerivs(TrialWF& psi,
                                               ParticleSystem& P,
                                               const TunableParamSet& optimizable_params,
                                               Vector<ValueType>& logpsi_param_derivs,
                                               Vector<ValueType>& param_deriv_local_op);

  static std::vector<MCHamiltonian::FullReal> batch_evalEnergyAndParamDerivs(
      const RefListWithHead<MCHamiltonian>& ham_batch,
      const RefListWithHead<TrialWF>& wavefunction_batch,
      const RefListWithHead<ParticleSystem>& particle_sets,
      const TunableParamSet& optimizable_params,
      ParamTable<ValueType>& logpsi_param_derivs,
      ParamTable<ValueType>& param_deriv_local_op);

  void evaluateIonDerivsViaWrapper(ParticleSystem& P,
                             ParticleSystem& ion_pset_ptr,
                             TrialWF& trial_wavefunction,
                             TrialWFDerivEvaluator& deriv_wrap,
                             ParticleSystem::ParticleCoordList& ion_grad,
                             ParticleSystem::ParticleCoordList& wave_grad);

  void evaluateStrainDerivsViaWrapper(ParticleSystem& P,
                                TrialWF& trial_wavefunction,
                                TrialWFDerivEvaluator& deriv_wrap,
                                FullTensor<WorkFloatType, CORE_DIM>& strain_energy_deriv,
                                FullTensor<WorkFloatType, CORE_DIM>& wave_strain_grad,
                                bool refresh_particleset = true);

  static void batch_evaluateStrainDerivsViaWrapper(const RefListWithHead<MCHamiltonian>& ham_batch,
                                          const RefListWithHead<TrialWF>& wavefunction_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const RefList<FullTensor<WorkFloatType, CORE_DIM>>& strain_energy_deriv_list,
                                          const RefList<FullTensor<WorkFloatType, CORE_DIM>>& wave_strain_grad_list);

  void evaluateElectronGradient(TrialWF& psi, ParticleSystem& P, ParticleSystem::ParticleCoordList& EDerivOut, WorkFloatType delta = 1e-5);

  void accumulateIonForceTerms(ParticleSystem& P,
                         ParticleSystem& ion_pset_ptr,
                         TrialWF& psi,
                         ParticleSystem::ParticleCoordList& direct_terms,
                         ParticleSystem::ParticleCoordList& basis_terms,
                         ParticleSystem::ParticleCoordList& wave_grad);

  int applyNonLocalMoves(TrialWF& psi, ParticleSystem& P, TmoveOperator& nonlocal_mover);

  void evalDiffusionAndDrift(ParticleSystem& P, int iel, SpatialTensor& D, PointVec& K)
  {
    if (l2_pot_ptr != nullptr)
      std::tie(D, K) = l2_pot_ptr->evaluateDiffDrift(P, iel);
  }

  void evalDiffusionTensor(ParticleSystem& P, int iel, SpatialTensor& D)
  {
    if (l2_pot_ptr != nullptr)
      D = l2_pot_ptr->evaluateDiffusion(P, iel);
  }

  bool has_potential_diffusion() const { return l2_pot_ptr != nullptr; }

  static void batch_evalDiffusionAndDrift(const RefListWithHead<MCHamiltonian>& ham_batch,
                             const RefListWithHead<ParticleSystem>& particle_sets,
                             int iel,
                             std::vector<SpatialTensor>& walker_tensors,
                             std::vector<PointVec>& drift_shift);

  static void batch_evalDiffusionTensor(const RefListWithHead<MCHamiltonian>& ham_batch,
                            const RefListWithHead<ParticleSystem>& particle_sets,
                            int iel,
                            std::vector<SpatialTensor>& walker_tensors);

  static std::vector<int> batch_applyNonLocalMoves(const RefListWithHead<MCHamiltonian>& ham_batch,
                                               const RefListWithHead<TrialWF>& wavefunction_batch,
                                               const RefListWithHead<ParticleSystem>& particle_sets,
                                               TmoveOperator& nonlocal_mover);
  FullReal evaluateVariationalEnergy(TrialWF& psi, ParticleSystem& P, bool drop_nlpp);

  FullReal computeEnsembleMean();

  const std::string& displayName() const { return objectLabel; }

  bool get(std::ostream& os) const;

  void attachRandomSource(RngInterface<FullReal>* rng);

  static void refreshComponent(HamiltonianTerm& op, MCHamiltonian& ham, ParticleSystem& particle_set);
  static void refreshKinetic(MCHamiltonian& ham, ParticleSystem& particle_set);

  void registerResources(WorkspacePool& resource_bundle) const;
  static void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<MCHamiltonian>& ham_batch);
  static void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<MCHamiltonian>& ham_batch);

  std::unique_ptr<MCHamiltonian> makeReplica(ParticleSystem& qp, TrialWF& psi) const;

private:
  static constexpr std::array<std::string_view, 8> known_quantity_names_{"walker_weight", "LocalEnergy", "LocalPotential",
                                                                         "Vq",     "Vc",          "Vqq",
                                                                         "Vqc",    "Vcc"};

  int propertyOffset;
  int collectCount;
  FullReal LocalEnergy;
  FullReal KineticTerm;
  FullReal StagedEnergy;
  const std::string objectLabel;
  std::vector<std::unique_ptr<HamiltonianTerm>> H;
  bool holdsPhysicalNLPP_;
  AngMomSqPotential* l2_pot_ptr;
  std::vector<std::unique_ptr<HamiltonianTerm>> extra_ops;
  WallTimer& eval_stopwatch_;
  WallTimer& eval_vals_paramgrad_stopwatch_;
  WallTimer& eval_ion_derivs_via_wrapper_stopwatch_;
  WallTimer& strain_total_stopwatch_;
  WallTimer& strain_setup_stopwatch_;
  WallTimer& strain_jastrow_stopwatch_;
  WallTimer& strain_orbital_stopwatch_;
  WallTimer& strain_dbasis_stopwatch_;
  WallTimer& strain_direct_stopwatch_;
  std::vector<std::reference_wrapper<WallTimer>> brancher_timers_;
  std::map<std::string, std::string> operator_kind_map;
  PropertyRecord ObservableSet;
  void reinitObservables(int start, int collectable_total);

  void reportToProbes();
  static RefListWithHead<HamiltonianTerm> extract_op_refs(const RefListWithHead<MCHamiltonian>& ham_batch, int id);


  struct MCHamiltonianMultiWalkerResource;
  WorkspaceHandle<MCHamiltonianMultiWalkerResource> batch_scratch_handle_;
};
}
#endif
