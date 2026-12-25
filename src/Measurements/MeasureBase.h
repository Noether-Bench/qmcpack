

#ifndef SIMLIB_MEASUREBASE_H
#define SIMLIB_MEASUREBASE_H

#include "SpatialSets/ParticleSystem.h"
#include "CoreData/PeriodicFileSpec.h"
#include "MiscTools/DefaultRng.h"
#include "MCHamiltonians/ObservableWriter.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalTypeTraits.h"
#include "type_traits/DataScope.h"
#include "hdf/h5io_store.h"
#include <bitset>

namespace simlib
{
class TrialWF;
namespace test_hooks
{
class MeasureBaseAccessor;
}
class MeasureBase
{
public:
  using MCTRAITS             = MCTraits;
  using FullReal = MCTRAITS::FullReal;
  using LatticeWalker        = Replica<MCTraits, ParticleOnLatticeTraits>;
  using WorkFloat             = MCTRAITS::WorkFloatType;
  using ValueBuffer             = std::vector<WorkFloat>;

  MeasureBase(DataScope storage_scope, const std::string& name, const std::string& type);
  virtual ~MeasureBase() = default;

  virtual void accumulate(const RefList<LatticeWalker>& walker_list,
                          const RefList<ParticleSystem>& walker_particle_sets,
                          const RefList<TrialWF>& trial_wf_refs,
                          const RefList<MCHamiltonian>& hamiltonian_refs,
                          RngInterface<FullReal>& rng) = 0;

  virtual void merge_tallies(const RefList<MeasureBase>& operator_est_list);
  virtual void zero(RefList<MeasureBase>& operator_est_list);

  virtual void scaleByWeight(MCTRAITS::WorkFloatType inverseWeight);

  virtual void beginBlock(int step_count) = 0;

  virtual void closeBlockAccumulation() {};

  const std::vector<MCTRAITS::WorkFloatType>& tallyData() const { return storage_; }
  std::vector<MCTRAITS::WorkFloatType>& tallyData() { return storage_; }

  virtual std::size_t packedDataCount() const { return storage_.size(); }


  virtual void serializeToBuffer(PackedBuffer<WorkFloat>& buffer) const;
  virtual void deserializeFromBuffer(PackedBuffer<WorkFloat>& buffer);

  virtual void declareOperatorDatasets(h5io_store& file) {}

  virtual std::unique_ptr<MeasureBase> cloneForCohort() const = 0;

  virtual void write(h5io_store& file);

  virtual void zero(RefList<MeasureBase>& operator_est_list) const;

  virtual void zero();

  MCTRAITS::FullReal get_walker_weight_sum() const { return accumulated_weight_; }

  const std::string& getLabel() const { return estimator_name_; }
  const std::string& getKindTag() const { return type_tag_; }

  virtual void attachListeners(MCHamiltonian& ham_head) {};

  bool needsListener() { return needs_listener_; }

  DataScope get_storage_scope() const { return storage_scope_; }

protected:
  MeasureBase(const MeasureBase& oth);

  DataScope storage_scope_;

  std::string estimator_name_;
  std::string type_tag_;

  MCTRAITS::FullReal accumulated_weight_;

  std::vector<ObservableWriter> hdf_descriptors_;

  ValueBuffer storage_;

  bool needs_listener_ = false;

  friend test_hooks::MeasureBaseAccessor;
};
}
#endif
