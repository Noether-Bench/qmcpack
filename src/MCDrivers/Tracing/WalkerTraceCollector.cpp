

#include "WalkerTraceCollector.h"

#include "SpatialSets/Walkers/Replica.h"
#include "SpatialSets/ParticleSystem.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCHamiltonians/MCHamiltonian.h"


namespace simlib
{

using LatticeWalker = Replica<MCTraits, ParticleOnLatticeTraits>;

WalkerTraceCollector::WalkerTraceCollector(const WalkerTraceState& state)
    : walker_trace_collector_timers_(getGlobalRegistry(), build_timer_names(estimator_name_), timer_level_mid), state_(state)
{
  init();
}


void WalkerTraceCollector::init()
{
  property_filter = {"SqDispAccepted", "SqDispProposed", "LocalEnergy", "LocalPotential", "Kinetic",
                        "ElectronRepulsion",   "ElectronNuclear",    "LocalECP",    "NonLocalECP"};
  local_energy_pos       = -1;
  step_count.resize(0);
  energy_values.resize(0);
  walker_scalar_int_buffer.label  = "walker_property_int";
  walker_scalar_real_buffer.label = "walker_property_real";
  walker_per_particle_real_buffer.label = "walker_particle_real";
}


void WalkerTraceCollector::beginBlock()
{
  if (!state_.traces_active)
    return;

  ScopedWallTimer timer_handle(walker_trace_collector_timers_[StopWatch::BEGIN_BLOCK]);

  if (state_.verbose)
    run_log() << "WalkerTraceCollector::beginBlock " << std::endl;
  clearBuffers();
}


void WalkerTraceCollector::merge_tallies(const LatticeWalker& walker,
                                 const ParticleSystem& particle_set,
                                 const TrialWF& wfn,
                                 const MCHamiltonian& ham,
                                 int sample_step)
{
  if (!state_.traces_active)
    return;

  ScopedWallTimer timer_handle(walker_trace_collector_timers_[StopWatch::GATHER]);

  int step_counter = (!((sample_step == -1)) ? (sample_step) : (particle_set.step_counter));
  if (step_counter % state_.sample_period != 0)
    return;

  auto& bsi = walker_scalar_int_buffer;
  auto& bsr = walker_scalar_real_buffer;
  auto& bar = walker_per_particle_real_buffer;

  size_t num_sample_particles = walker.R.size();
  size_t ndim       = walker.R[0].size();
  Rscratch.resize(num_sample_particles, ndim);
  for (size_t p = 0; p < num_sample_particles; ++p)
    for (size_t d = 0; d < ndim; ++d)
      Rscratch(p, d) = (WTrace::WorkFloat)walker.R[p][d];
  bar.merge_tallies("R", Rscratch);
  if (particle_set.usesSpinor())
  {
    Sscratch.resize(num_sample_particles);
    for (size_t p = 0; p < num_sample_particles; ++p)
      Sscratch(p) = (WTrace::WorkFloat)walker.spin_moves[p];
    bar.merge_tallies("S", Sscratch);
  }
  grad_scratch.resize(num_sample_particles, ndim);
  for (size_t p = 0; p < num_sample_particles; ++p)
  {
    const auto& grad_p = particle_set.G[p];
    for (size_t d = 0; d < ndim; ++d)
      grad_scratch(p, d) = (WTrace::WfnScalar)grad_p[d];
  }
  bar.merge_tallies("G", grad_scratch);
  lapl_scratch.resize(num_sample_particles);
  for (size_t p = 0; p < num_sample_particles; ++p)
    lapl_scratch(p) = (WTrace::WfnScalar)particle_set.L[p];
  bar.merge_tallies("L", lapl_scratch);
  bar.finishRecord();

  bsi.merge_tallies("sample_step", (WTrace::Int)step_counter);
  bsi.merge_tallies("id", (WTrace::Int)walker.fetchWalkerId());
  bsi.merge_tallies("parent_id", (WTrace::Int)walker.getSourceSerial());
  bsi.merge_tallies("age", (WTrace::Int)walker.Age);
  bsi.finishRecord();

  bsr.merge_tallies("walker_weight", (WTrace::WorkFloat)walker.BranchWeight);
  bsr.merge_tallies("multiplicity", (WTrace::WorkFloat)walker.CopyCount);
  bsr.merge_tallies("log_amplitude", (WTrace::WorkFloat)wfn.readLogAmplitude());
  bsr.merge_tallies("wave_angle", (WTrace::WorkFloat)wfn.readPhaseAngle());
  const auto& property_labels = particle_set.PropertyTable.Labels;
  if (bsr.layout_pending)
  {
    const size_t property_count = particle_set.PropertyTable.size();
    for (size_t n = 0; n < property_count; ++n)
    {
      auto& name  = property_labels[n];
      auto& value = walker.PropertyStore(0, n);
      if (property_filter.find(name) != property_filter.end())
      {
        bsr.merge_tallies(name, (WTrace::WorkFloat)value);
        kept_property_ids.push_back(n);
      }
      if (name == "LocalEnergy")
        local_energy_pos = n;
    }
    if (local_energy_pos < 0)
      throw std::runtime_error("LogCollector::merge_tallies  local_energy_pos must not be negative");
  }
  else
    for (auto n : kept_property_ids)
    {
      auto& name  = property_labels[n];
      auto& value = walker.PropertyStore(0, n);
      bsr.merge_tallies(name, (WTrace::WorkFloat)value);
    }
  auto& gv      = grad_scratch.backingStore();
  const size_t grad_count = gv.size();
  WTrace::WorkFloat dr = std::numeric_limits<WTrace::WorkFloat>::max();
  for (size_t n = 0; n < grad_count; ++n)
    dr = std::min(dr, std::abs(1. / std::real(gv[n])));
  auto min_node_distance    = dr;
  WTrace::WorkFloat log_mod_grad_sq = 0.;
  for (size_t n = 0; n < grad_count; ++n)
    log_mod_grad_sq += std::real(gv[n]) * std::real(gv[n]);
  WTrace::WorkFloat log_phase_grad_sq = 0.;
  for (size_t n = 0; n < grad_count; ++n)
    log_phase_grad_sq += std::imag(gv[n]) * std::imag(gv[n]);
  bsr.merge_tallies("min_node_distance", min_node_distance);
  bsr.merge_tallies("log_mod_grad_sq", log_mod_grad_sq);
  bsr.merge_tallies("log_phase_grad_sq", log_phase_grad_sq);
  bsr.finishRecord();

  step_count.push_back((size_t)step_counter);
  energy_values.push_back((WTrace::WorkFloat)walker.PropertyStore(0, local_energy_pos));
}


void WalkerTraceCollector::clearBuffers()
{
  if (state_.verbose)
    run_log() << "WalkerTraceCollector::reset_buffers" << std::endl;
  walker_scalar_int_buffer.clearRows();
  walker_scalar_real_buffer.clearRows();
  walker_per_particle_real_buffer.clearRows();
  step_count.resize(0);
  energy_values.resize(0);
}


void WalkerTraceCollector::verifyBuffers()
{
  ScopedWallTimer timer_handle(walker_trace_collector_timers_[StopWatch::VERIFY_BUFFERS]);

  if (state_.verbose)
    run_log() << "WalkerTraceCollector::verifyBuffers" << std::endl;
  size_t row_total       = walker_scalar_int_buffer.row_total();
  auto scalar_real_mismatch = walker_scalar_real_buffer.row_total() != row_total;
  auto per_particle_real_mismatch = walker_per_particle_real_buffer.row_total() != row_total;
  auto steps_mismatch     = step_count.size() != row_total;
  auto energies_mismatch  = energy_values.size() != row_total;
  auto any_mismatch       = scalar_real_mismatch || per_particle_real_mismatch || steps_mismatch || energies_mismatch;

  if (scalar_real_mismatch)
    run_log() << "WalkerTraceCollector::verifyBuffers  walker_scalar_real_buffer row count does not match\n";
  if (per_particle_real_mismatch)
    run_log() << "WalkerTraceCollector::verifyBuffers  walker_per_particle_real_buffer row count does not match\n";
  if (steps_mismatch)
    run_log() << "WalkerTraceCollector::verifyBuffers  steps entry count does not match\n";
  if (energies_mismatch)
    run_log() << "WalkerTraceCollector::verifyBuffers  energies entry count does not match\n";
  if (any_mismatch)
    throw std::runtime_error("WalkerTraceCollector::verifyBuffers  buffer lengths do not match");
}


}
