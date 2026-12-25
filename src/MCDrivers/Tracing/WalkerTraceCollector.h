

#ifndef SIMLIB_WALKERTRACECOLLECTOR_H
#define SIMLIB_WALKERTRACECOLLECTOR_H

#include "WalkerTraceBuffer.h"
#include "MiscTools/TimerRegistry.h"

namespace simlib
{

template<class QT, class PT>
class Replica;
class ParticleSystem;
class TrialWF;
class MCHamiltonian;
using LatticeWalker = Replica<MCTraits, ParticleOnLatticeTraits>;


struct WalkerTraceState
{
  bool traces_active = false;
  int sample_period = 1;
  bool verbose = false;
};


class WalkerTraceCollector
{
public:
  std::vector<size_t> step_count;
  std::vector<WTrace::WorkFloat> energy_values;
  WalkerTraceBuffer<WTrace::Int> walker_scalar_int_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> walker_scalar_real_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> walker_per_particle_real_buffer;

  std::unordered_set<std::string> property_filter;
  std::vector<size_t> kept_property_ids;
  int local_energy_pos;

private:
  static constexpr std::string_view estimator_name_{"WalkerTraceCollector"};
  enum StopWatch
  {
    BEGIN_BLOCK = 0,
    GATHER,
    VERIFY_BUFFERS
  };
  static constexpr std::array<std::string_view, 3> timer_labels_{"start", "merge_tallies", "check_buffers"};
  static TimerLabelList_t<StopWatch> build_timer_names(const std::string_view& buffer_label)
  {
    TimerLabelList_t<StopWatch> timer_entries;
    using namespace std::string_literals;
    std::string prefix{"WalkerLog:"s + std::string{buffer_label} + "::"s};
    for (std::size_t i = 0; i < timer_labels_.size(); ++i)
      timer_entries.push_back({static_cast<StopWatch>(i), prefix + std::string{timer_labels_[i]}});
    return timer_entries;
  }
  TimerGroup_t walker_trace_collector_timers_;

  NdArray<WTrace::WorkFloat, 2> Rscratch;
  NdArray<WTrace::WorkFloat, 1> Sscratch;
  NdArray<WTrace::WfnScalar, 2> grad_scratch;
  NdArray<WTrace::WfnScalar, 1> lapl_scratch;
  WalkerTraceState state_;

public:
  WalkerTraceCollector(const WalkerTraceState& state);
  WalkerTraceCollector(WalkerTraceCollector&& other)            = default;
  WalkerTraceCollector& operator=(WalkerTraceCollector&& other) = default;
  void beginBlock();

  void merge_tallies(const LatticeWalker& walker,
               const ParticleSystem& particle_set,
               const TrialWF& wfn,
               const MCHamiltonian& ham,
               int sample_step = -1);

  void verifyBuffers();

private:
  void init();

  void clearBuffers();
};


}

#endif
