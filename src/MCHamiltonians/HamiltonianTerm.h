

#ifndef SIMLIB_HAMILTONIANTERM_H
#define SIMLIB_HAMILTONIANTERM_H

#include "SpatialSets/ParticleSystem.h"
#include "CoreData/PeriodicFileSpec.h"
#include "MiscTools/DefaultRng.h"
#include "MCHamiltonians/ObservableWriter.h"
#include "Collections/MinimalCollections/ParamTable.hpp"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include "MCHamiltonians/ValueHooks.hpp"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include <array>
#include <bitset>
#include <memory>

namespace simlib
{
class WalkerPopulation;

class TrialWF;
class MCHamiltonian;
class WorkspacePool;
class TmoveOperator;
struct TmoveRecord;

class HamiltonianTerm : public MCTraits
{
public:
  using Result_t = FullReal;

  using OrbitalValueTable = ORBITALSet::OrbitalValueTable;
  using OrbitalGradTable  = ORBITALSet::OrbitalGradTable;

  using PooledValues = ParticleSystem::FlatBuffer_t;

  using SampleConfig_t = ParticleSystem::SampleConfig_t;

  using ParticleRealList = ParticleSystem::ScalarReal;

  using OrbitalByName = ORBITALSet::OrbitalByName;

  using ObserverLists = std::vector<ValueHookVector<WorkFloatType>>;

  enum EnergyTerms
  {
    KINETIC_DOMAIN = 0,
    POT_ENERGY_DOMAIN,
    NO_ENERGY_TERM
  };

  enum ParticleClasses
  {
    NO_PARTICLE_CLASS = 0,
    NONQUANTAL,
    QUANTAL,
    NONQUANTAL_NONQUANTAL,
    QUANTAL_NONQUANTAL,
    QUANTAL_QUANTAL
  };

  enum
  {
    BASE_MODE     = 0,
    PARAMETER_DEPENDENT = 1,
    RATIO_MODE = 2,
    OBSERVABLE    = 3,
    ACCUMULATE_BIT = 4,
    PSEUDOCORE    = 5,
  };

  HamiltonianTerm();

  virtual ~HamiltonianTerm() = default;

  virtual bool usesWavefunction() const { return true; }


  std::bitset<8>& getUpdateBits() noexcept;

  Result_t valueAt() const noexcept;

  std::string displayName() const noexcept;

  virtual std::string classIdentifier() const = 0;

  void setLabel(const std::string name) noexcept;


  virtual Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) = 0;

  virtual bool get(std::ostream& os) const = 0;

  virtual std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const = 0;


  virtual void declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer);

  virtual void declareObservables(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const;

  virtual void declareGridOutputs(std::vector<ObservableWriter>& obs_schema, h5io_store& file) const;

  virtual void writeObservableValues(PropertyRecord& plist);

  virtual void writeParticleValues(PropertyRecord& plist, int offset);

  virtual void bindWalker(SampleConfig_t& TrackedWalker);

  virtual Result_t evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P);

  virtual void batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                           const RefListWithHead<TrialWF>& wavefunction_batch,
                           const RefListWithHead<ParticleSystem>& particle_sets) const;

  virtual void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                      const RefListWithHead<TrialWF>& wavefunction_batch,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      const ObserverLists& observers,
                                      const ObserverLists& ion_observer_lists) const;

  virtual void batch_evaluateWithParamDerivs(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                   const RefListWithHead<TrialWF>& wavefunction_batch,
                                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                                   const TunableParamSet& optimizable_params,
                                                   const ParamTable<ValueType>& logpsi_param_derivs,
                                                   ParamTable<ValueType>& param_deriv_local_op) const;

  virtual Result_t handleRejectedMove(ParticleSystem& P);

  virtual Result_t evaluateWithTmoves(TrialWF& psi, ParticleSystem& P);

  virtual void batch_evaluateWithTmoves(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                        const RefListWithHead<TrialWF>& wavefunction_batch,
                                        const RefListWithHead<ParticleSystem>& particle_sets) const;

  virtual void batch_evaluatePerParticleWithKinetic(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                   const RefListWithHead<TrialWF>& wavefunction_batch,
                                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                                   const ObserverLists& observers,
                                                   const ObserverLists& ion_observer_lists) const;


  virtual Result_t evaluateValueWithParamDerivs(TrialWF& psi,
                                               ParticleSystem& P,
                                               const TunableParamSet& optimizable_params,
                                               const Vector<ValueType>& logpsi_param_derivs,
                                               Vector<ValueType>& param_deriv_local_op);

  virtual void accumulateIonForceTerms(ParticleSystem& P,
                                 ParticleSystem& ion_pset_ptr,
                                 TrialWF& psi,
                                 ParticleSystem::ParticleCoordList& direct_term,
                                 ParticleSystem::ParticleCoordList& basis_corr_term);

  virtual void computeStressComponent(ParticleSystem& P,
                                    const int mu,
                                    const int nu,
                                    TrialWF& psi,
                                    ValueType& direct_term,
                                    ValueType& basis_corr_term);

  virtual void computeStressTensorTerms(ParticleSystem& P,
                                          TrialWF& psi,
                                          FullTensor<WorkFloatType, CORE_DIM>& direct_term,
                                          FullTensor<WorkFloatType, CORE_DIM>& basis_corr_term);
  inline virtual void buildOneBodyOpMatrix(ParticleSystem& P,
                                              const TrialWFDerivEvaluator& psi,
                                              std::vector<OrbitalValueTable>& B)
  {}

  inline virtual void buildOneBodyForceDerivMatrix(ParticleSystem& P,
                                                        ParticleSystem& emitter,
                                                        const TrialWFDerivEvaluator& psi,
                                                        const int iat,
                                                        std::vector<std::vector<OrbitalValueTable>>& force_op_matrices)
  {}

  inline virtual void buildOneBodyStrainDerivMatrix(ParticleSystem& P,
                                                         const TrialWFDerivEvaluator& psi,
                                                         const int mu,
                                                         const int nu,
                                                         std::vector<OrbitalValueTable>& strain_op_matrices)
  {}

  using StrainDerivTables = std::array<std::vector<OrbitalValueTable>, CORE_DIM * CORE_DIM>;

  virtual void buildOneBodyStrainDerivMatrices(ParticleSystem& P,
                                                   const TrialWFDerivEvaluator& psi,
                                                   StrainDerivTables& strain_op_matrices);
  virtual int makeTmovesPbyP(TrialWF& psi, ParticleSystem& P, TmoveOperator& nonlocal_mover) { return 0; }

  virtual void refreshSource(ParticleSystem& s);

  virtual Result_t computeEnsembleMean();

  virtual void registerResources(WorkspacePool& resource_bundle) const;

  virtual void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const;

  virtual void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<HamiltonianTerm>& operator_batch) const;

  virtual void attachRandomSource(RngInterface<FullReal>* rng);

  virtual void installReplica(ParticleSystem& qp, TrialWF& psi, MCHamiltonian& target_hamiltonian) const;



  virtual void notifyPerParticleListener() { listener_attached_ = true; }

  bool isNonquantal() const noexcept;
  bool isQuantal() const noexcept;
  bool isNonquantalNonquantal() const noexcept;
  bool isQuantalNonquantal() const noexcept;
  bool isQuantalQuantal() const noexcept;

  bool getUpdateBit(const int i) const noexcept;

  bool isPseudoCore() const noexcept;

  bool hasAnyListener() const noexcept;

protected:
  std::bitset<8> move_scheme_;

  Result_t stored_value_;

  std::string tally_label_;


  int property_slot_;

  Result_t pending_value_;

  SampleConfig_t* bound_walker_;



  virtual bool put(xmlNodePtr cur) = 0;



  void setEnergyTerm(EnergyTerms energy_regime);

  void assignDomain(ParticleClasses new_domain);

  void oneBodyParticleClass(const ParticleSystem& P);

  void twoBodyParticleClass(const ParticleSystem& P);

  void twoBodyParticleClass(const ParticleSystem& P1, const ParticleSystem& P2);

  void registerPropertySlot(PropertyRecord& plist);

private:

  bool listener_attached_ = false;

  ParticleClasses particle_class_;
  EnergyTerms energy_term_;

  bool energyTermValid(EnergyTerms energy_regime) const noexcept;

  bool isValidDomain(ParticleClasses new_domain) const noexcept;
};

class TermDependsOnlyOnParticleSet : public HamiltonianTerm
{
public:
  virtual Result_t tally_walker_energies(ParticleSystem& particle_set)                       = 0;
  virtual std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& particle_set) const = 0;
  virtual void batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                           const RefListWithHead<ParticleSystem>& particle_sets) const
  {
    assert(this == &operator_batch.getHead());
    for (int iw = 0; iw < operator_batch.size(); iw++)
      operator_batch.getDowncastElement<TermDependsOnlyOnParticleSet>(iw).tally_walker_energies(particle_sets[iw]);
  }

  virtual void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      const ObserverLists& observers,
                                      const ObserverLists& ion_observer_lists) const
  {
    batch_evaluate(operator_batch, particle_sets);
  }

  bool usesWavefunction() const final { return false; }

private:
  inline std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& particle_set, TrialWF& psi) const final
  {
    return makeReplica(particle_set);
  }

  inline void batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                          const RefListWithHead<TrialWF>& wavefunction_batch,
                          const RefListWithHead<ParticleSystem>& particle_sets) const final
  {
    batch_evaluate(operator_batch, particle_sets);
  }

  inline void batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                     const RefListWithHead<TrialWF>& wavefunction_batch,
                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                     const ObserverLists& observers,
                                     const ObserverLists& ion_observer_lists) const final
  {
    batch_evaluatePerParticle(operator_batch, particle_sets, observers, ion_observer_lists);
  }

  inline void batch_evaluateWithTmoves(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                       const RefListWithHead<TrialWF>& wavefunction_batch,
                                       const RefListWithHead<ParticleSystem>& particle_sets) const final
  {
    batch_evaluate(operator_batch, particle_sets);
  }

  inline void batch_evaluatePerParticleWithKinetic(
      const RefListWithHead<HamiltonianTerm>& operator_batch,
      const RefListWithHead<TrialWF>& wavefunction_batch,
      const RefListWithHead<ParticleSystem>& particle_sets,
      const ObserverLists& observers,
      const ObserverLists& ion_observer_lists) const final
  {
    batch_evaluatePerParticle(operator_batch, particle_sets, observers, ion_observer_lists);
  }

  inline Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& particle_set) final { return tally_walker_energies(particle_set); }
};
}
#endif
