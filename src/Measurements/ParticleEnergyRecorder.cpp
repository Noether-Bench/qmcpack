
#include "ParticleEnergyRecorder.h"
#include <algorithm>
#include <functional>
#include "MiscTools/test_support/BraceLiteralFormat.hpp"

namespace simlib
{

using namespace std::string_literals;

ParticleEnergyRecorder::ParticleEnergyRecorder(ParticleEnergyRecorderInput&& input, int rank)
    : MeasureBase(DataScope::cohort, input.get_name(), std::string{ParticleEnergyRecorderInput::type_label}),
      input_settings(input),
      process_id_(rank)
{
  cohort_values_by_label_ = {{"local_potential"s, potential_term_samples_},
                               {"energy_sample"s, total_energy_samples_},
                               {"ion_potential"s, ion_term_samples_},
                               {"kinetic_energy"s, kinetic_term_samples_}};

  needs_listener_ = true;

  std::string filename("process_id_" + std::to_string(process_id_) + "_" + input_settings.get_name() + ".dat");
  process_file_.open(filename, std::ios::out);
}

ParticleEnergyRecorder::ParticleEnergyRecorder(ParticleEnergyRecorder& source_logger, DataScope dl)
    : MeasureBase(dl, source_logger.getLabel(), std::string{ParticleEnergyRecorderInput::type_label}),
      parent_logger_(makeNullableRef(source_logger)),
      input_settings(source_logger.input_settings)
{
  cohort_values_by_label_ = {{"local_potential"s, potential_term_samples_},
                               {"energy_sample"s, total_energy_samples_},
                               {"ion_potential"s, ion_term_samples_},
                               {"kinetic_energy"s, kinetic_term_samples_}};

  needs_listener_ = true;
  storage_scope_     = dl;
}

ValueHookVector<MCTraits::WorkFloatType>::ReportCallback ParticleEnergyRecorder::makeReporter()
{
  return makeReporter(total_energy_samples_);
}

ValueHookVector<MCTraits::WorkFloatType>::ReportCallback ParticleEnergyRecorder::makeReporter(CohortLogValues& values)
{
  auto& perNameValues = values;
  return [&perNameValues](const int walker_slot, const std::string& name, const Vector<WorkFloat>& sampleValues) {
    if (walker_slot >= perNameValues[name].size())
      perNameValues[name].resize(walker_slot + 1);
    perNameValues[name][walker_slot] = sampleValues;
  };
}

void ParticleEnergyRecorder::attachListeners(MCHamiltonian& ham_head)
{
  ValueHookVector<WorkFloat> local_energy_feed(tally_label_, makeReporter(total_energy_samples_));
  ValueHookVector<WorkFloat> local_potential_feed(tally_label_, makeReporter(potential_term_samples_));
  ValueHookVector<WorkFloat> local_ion_potential_feed(tally_label_, makeReporter(ion_term_samples_));
  ValueHookVector<WorkFloat> kinetic_feed(tally_label_, makeReporter(kinetic_term_samples_));
  MCHamiltonian::batch_registerLocalEnergyProbe(ham_head, local_energy_feed);
  MCHamiltonian::batch_registerLocalPotentialProbe(ham_head, local_potential_feed);
  MCHamiltonian::batch_registerLocalIonPotentialProbe(ham_head, local_ion_potential_feed);
  MCHamiltonian::batch_registerKineticProbe(ham_head, kinetic_feed);
}

void ParticleEnergyRecorder::accumulate(const RefList<LatticeWalker>& walker_list,
                                              const RefList<ParticleSystem>& walker_particle_sets,
                                              const RefList<TrialWF>& trial_wf_refs,
                                              const RefList<MCHamiltonian>& hamiltonian_refs,
                                              RngInterface<FullReal>& rng)

{
  walker_id_list_.clear();
  for (LatticeWalker& walker : walker_list)
    walker_id_list_.push_back(walker.fetchWalkerId());
  parent_logger_->get().write(cohort_values_by_label_, walker_id_list_);

}

void ParticleEnergyRecorder::write(LabeledCohortLogValues& labeled_cohort_values, const std::vector<long>& walker_id_list)
{
  const std::lock_guard<std::mutex> lock(file_write_mutex_);
  for (auto& [label, cohort_values] : labeled_cohort_values)
  {
    for (auto& [axis_coord, values] : cohort_values)
    {
      process_file_ << "operator: " << axis_coord << '\n';
      for (int iw = 0; iw < values.size(); ++iw)
        process_file_ << " walker:" << walker_id_list[iw] << " " << BraceLiteralView(values[iw]) << '\n';
    }
    if (input_settings.get_echo_enabled())
    {
      for (auto& [axis_coord, values] : cohort_values)
      {
        std::cout << axis_coord << '\n';
        for (int iw = 0; iw < values.size(); ++iw)
          std::cout << " walker: " << walker_id_list[iw] << "  " << BraceLiteralView(values[iw]) << '\n';
      }
    }
  }
}

ParticleEnergyRecorder::WorkFloat ParticleEnergyRecorder::sumSelectedListeners(std::vector<std::string> selected_listeners)
{
  WorkFloat sum{0};
  for (auto& listener_tag : selected_listeners)
  {
    const auto& cohort_values = cohort_values_by_label_.at(listener_tag);
    for (auto& [axis_coord, values] : cohort_values)
      for (auto& sample_row : values)
        sum += std::accumulate(sample_row.begin(), sample_row.end(), 0.0);
  }
  return sum;
}

ParticleEnergyRecorder::WorkFloat ParticleEnergyRecorder::sumAllListeners()
{
  WorkFloat sum{0};
  for (auto& [label, cohort_values] : cohort_values_by_label_)
  {
    for (auto& [axis_coord, values] : cohort_values)
      for (auto& sample_row : values)
        sum += std::accumulate(sample_row.begin(), sample_row.end(), 0.0);
  }
  return sum;
}

std::unique_ptr<MeasureBase> ParticleEnergyRecorder::cloneForCohort() const
{
  std::size_t data_size    = storage_.size();
  auto replica_locality = storage_scope_;

  auto cloned_instance = std::make_unique<ParticleEnergyRecorder>(const_cast<ParticleEnergyRecorder&>(*this),
                                                              replica_locality);
  cloned_instance->tallyData().resize(data_size, 0.0);
  return cloned_instance;
}

void ParticleEnergyRecorder::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  int cohort_count = 0;
}

void ParticleEnergyRecorder::beginBlock(int step_count)
{
  ++block_counter_;
  process_file_ << "starting block:  " << block_counter_ << " step_count: " << step_count << "\n";
}

}
