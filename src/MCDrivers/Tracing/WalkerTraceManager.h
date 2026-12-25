

#ifndef SIMLIB_WALKERTRACEMANAGER_H
#define SIMLIB_WALKERTRACEMANAGER_H

#include "WalkerTraceCollector.h"
#include "type_traits/template_kinds.hpp"
#include "MiscTools/TimerRegistry.h"

namespace simlib
{


struct WalkerTraceInput;


class WalkerTraceManager
{
private:
  std::string file_base;
  MpiContext& mpi_context;
  WalkerTraceState state;
  std::unique_ptr<h5io_store> log_archive;
  bool hdf_layout_done;

  bool dump_per_particle;
  bool write_min_energy_data;
  bool write_max_energy_data;
  bool write_median_energy_data;

  std::vector<std::tuple<size_t, WTrace::WorkFloat, size_t, size_t>> energy_ranking;

  WalkerTraceBuffer<WTrace::Int> min_energy_scalar_int_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> min_energy_scalar_real_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> min_energy_per_particle_real_buffer;

  WalkerTraceBuffer<WTrace::Int> max_energy_scalar_int_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> max_energy_scalar_real_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> max_energy_per_particle_real_buffer;

  WalkerTraceBuffer<WTrace::Int> median_energy_scalar_int_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> median_energy_scalar_real_buffer;
  WalkerTraceBuffer<WTrace::WorkFloat> median_energy_per_particle_real_buffer;

  RefList<WalkerTraceCollector> active_collectors_;

  TimerGroup_t walker_trace_timers_;
  static constexpr std::string_view estimator_name_{"WalkerTraceManager"};
  enum StopWatch
  {
    BEGIN_BLOCK = 0,
    END_RUN,
    SAVE,
  };
  static constexpr std::array<std::string_view, 3> timer_labels_{"start", "grid_end_value", "write"};
  static TimerLabelList_t<StopWatch> build_timer_names(const std::string_view& buffer_label);

public:
  WalkerTraceManager(WalkerTraceInput& inp, bool logging_enabled, std::string output_prefix, MpiContext& comm);
  WalkerTraceManager& operator=(WalkerTraceManager&& other) = delete;
  WalkerTraceManager(WalkerTraceManager&& other)            = default;
  std::unique_ptr<WalkerTraceCollector> newTraceCollector() const;

  void beginRun(RefList<WalkerTraceCollector>&& run_collectors);

  void endRun();

  void saveBuffers();

private:
  void verifyCollectors(const RefList<WalkerTraceCollector>& run_collectors) const;

  void openOutput(const RefList<WalkerTraceCollector>& run_collectors);

  void closeOutput();

  void openHdfFile(const RefList<WalkerTraceCollector>& run_collectors);

  void saveBuffersToHdf();

  void closeHdfFile();
};


}

#endif
