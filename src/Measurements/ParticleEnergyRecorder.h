

#ifndef SIMLIB_PARTICLE_ENERGY_RECORDER_H
#define SIMLIB_PARTICLE_ENERGY_RECORDER_H
#include "Inputs/ParticleEnergyRecorderInput.h"
#include <string>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <optional>
#include <EngineRng.h>
#include "CoreContainers/CoreVector.h"
#include "MCHamiltonians/ValueHooks.hpp"
#include "type_traits/NullableRef.hpp"
namespace simlib
{

class ParticleEnergyRecorder : public MeasureBase
{
public:
  using WorkFloat                  = MCTraits::WorkFloatType;
  using CohortLogValues        = std::unordered_map<std::string, std::vector<Vector<WorkFloat>>>;
  using LabeledCohortLogValues = std::unordered_map<std::string, CohortLogValues&>;

  ParticleEnergyRecorder(ParticleEnergyRecorderInput&& input, int rank);
  ParticleEnergyRecorder(ParticleEnergyRecorder& other, DataScope storage_scope);

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<FullReal>& rng) override;

  OwnedPtr<MeasureBase> cloneForCohort() const override;
  void beginBlock(int step_count) override;

  void attachListeners(MCHamiltonian& ham_head) override;

  ValueHookVector<WorkFloat>::ReportCallback makeReporter();

  void merge_tallies(const RefList<MeasureBase>& erased_operator_list) override;

  void write(LabeledCohortLogValues& values_by_label, const std::vector<long>& ids_of_walkers);

  WorkFloat sumAllListeners();

  WorkFloat sumSelectedListeners(std::vector<std::string> selected_listeners);

  int get_block_counter() { return block_counter_; }

private:
  ValueHookVector<WorkFloat>::ReportCallback makeReporter(CohortLogValues& values);

  bool is_cohort_clone = false;
  const NullableRef<ParticleEnergyRecorder> parent_logger_;
  ParticleEnergyRecorderInput input_settings;
  int process_id_;
  CohortLogValues potential_term_samples_;
  CohortLogValues ion_term_samples_;
  CohortLogValues total_energy_samples_;
  CohortLogValues kinetic_term_samples_;

  LabeledCohortLogValues cohort_values_by_label_;

  std::vector<long> walker_id_list_;
  const std::string tally_label_{"ParticleEnergyRecorder"};
  std::fstream process_file_;
  std::mutex file_write_mutex_;
  int block_counter_ = 0;
};

}

#endif
