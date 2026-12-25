
#include "WalkerTraceManager.h"
#include "WalkerTraceInput.h"
#include "Threading/ThreadQuery.hpp"


namespace simlib
{

TimerLabelList_t<WalkerTraceManager::StopWatch> WalkerTraceManager::build_timer_names(const std::string_view& buffer_label)
{
  TimerLabelList_t<StopWatch> timer_entries;
  using namespace std::string_literals;
  std::string prefix{"WalkerLog:"s + std::string{buffer_label} + "::"s};
  for (std::size_t i = 0; i < timer_labels_.size(); ++i)
    timer_entries.push_back({static_cast<StopWatch>(i), prefix + std::string{timer_labels_[i]}});
  return timer_entries;
}


WalkerTraceManager::WalkerTraceManager(WalkerTraceInput& inp, bool logging_enabled, std::string output_prefix, MpiContext& comm)
    : file_base(output_prefix),
      mpi_context(comm),
      walker_trace_timers_(getGlobalRegistry(), build_timer_names(estimator_name_), timer_level_mid)
{
  bool driver_allows_traces = logging_enabled;

  bool traces_requested = inp.present;
  state.traces_active = traces_requested && driver_allows_traces;

  if (state.traces_active)
  {
    if (Threading::currentThreadId() == 0)
    {
      run_log() << "\n  WalkerTraceManager::put() " << std::endl;
      run_log() << "    logs requested      : " << traces_requested << std::endl;
      run_log() << "    driver allows logs  : " << driver_allows_traces << std::endl;
      run_log() << "    logs active         : " << state.traces_active << std::endl;
      run_log() << std::endl;
    }
    state.sample_period   = inp.get<int>("sample_period");
    state.verbose       = inp.get<bool>("verbose");
    bool ranked_selection      = inp.get<bool>("ranked_selection");
    dump_per_particle = inp.get<bool>("particle_entry");
    write_min_energy_data      = inp.get<bool>("min") && ranked_selection;
    write_max_energy_data      = inp.get<bool>("max") && ranked_selection;
    write_median_energy_data      = inp.get<bool>("median") && ranked_selection;
  }

  min_energy_scalar_int_buffer.label  = "wmin_property_int";
  min_energy_scalar_real_buffer.label = "wmin_property_real";
  min_energy_per_particle_real_buffer.label = "wmin_particle_real";

  max_energy_scalar_int_buffer.label  = "wmax_property_int";
  max_energy_scalar_real_buffer.label = "wmax_property_real";
  max_energy_per_particle_real_buffer.label = "wmax_particle_real";

  median_energy_scalar_int_buffer.label  = "wmed_property_int";
  median_energy_scalar_real_buffer.label = "wmed_property_real";
  median_energy_per_particle_real_buffer.label = "wmed_particle_real";

  hdf_layout_done = false;
}


void WalkerTraceManager::saveBuffers()
{
  if (!state.traces_active)
    return;

  ScopedWallTimer timer_handle(walker_trace_timers_[StopWatch::SAVE]);

  if (state.verbose)
    run_log() << "WalkerTraceManager::saveBuffers " << std::endl;

  if (write_min_energy_data)
  {
    min_energy_scalar_int_buffer.clearRows();
    min_energy_scalar_real_buffer.clearRows();
    min_energy_per_particle_real_buffer.clearRows();
  }
  if (write_max_energy_data)
  {
    max_energy_scalar_int_buffer.clearRows();
    max_energy_scalar_real_buffer.clearRows();
    max_energy_per_particle_real_buffer.clearRows();
  }
  if (write_median_energy_data)
  {
    median_energy_scalar_int_buffer.clearRows();
    median_energy_scalar_real_buffer.clearRows();
    median_energy_per_particle_real_buffer.clearRows();
  }

  const RefList<WalkerTraceCollector>& run_collectors = active_collectors_;
  if (write_min_energy_data || write_max_energy_data || write_median_energy_data)
  {
    for (size_t c = 0; c < run_collectors.size(); ++c)
    {
      WalkerTraceCollector& tc = run_collectors[c];
      tc.verifyBuffers();
      for (size_t r = 0; r < tc.energy_values.size(); ++r)
        energy_ranking.push_back(std::make_tuple(tc.step_count[r], tc.energy_values[r], c, r));
    }
    std::sort(energy_ranking.begin(), energy_ranking.end());
    size_t n = 0;
    size_t n1, n2;
    size_t previous_sample;
    for (auto& v : energy_ranking)
    {
      auto sample_step = std::get<0>(v);
      if (n == 0)
      {
        n1        = n;
        previous_sample = sample_step;
      }
      if (sample_step != previous_sample || n == energy_ranking.size() - 1)
      {
        if (sample_step != previous_sample)
          n2 = n - 1;
        if (n == energy_ranking.size() - 1)
          n2 = n;
        auto min_rank = n1;
        auto upper_index = n2;
        auto mid_rank = (n1 + n2) / 2;
        size_t c, r;
        if (write_min_energy_data)
        {
          c                      = std::get<2>(energy_ranking[min_rank]);
          r                      = std::get<3>(energy_ranking[min_rank]);
          WalkerTraceCollector& tc = run_collectors[c];
          min_energy_scalar_int_buffer.copyRowFrom(tc.walker_scalar_int_buffer, r);
          min_energy_scalar_real_buffer.copyRowFrom(tc.walker_scalar_real_buffer, r);
          min_energy_per_particle_real_buffer.copyRowFrom(tc.walker_per_particle_real_buffer, r);
        }
        if (write_max_energy_data)
        {
          c                      = std::get<2>(energy_ranking[upper_index]);
          r                      = std::get<3>(energy_ranking[upper_index]);
          WalkerTraceCollector& tc = run_collectors[c];
          max_energy_scalar_int_buffer.copyRowFrom(tc.walker_scalar_int_buffer, r);
          max_energy_scalar_real_buffer.copyRowFrom(tc.walker_scalar_real_buffer, r);
          max_energy_per_particle_real_buffer.copyRowFrom(tc.walker_per_particle_real_buffer, r);
        }
        if (write_median_energy_data)
        {
          c                      = std::get<2>(energy_ranking[mid_rank]);
          r                      = std::get<3>(energy_ranking[mid_rank]);
          WalkerTraceCollector& tc = run_collectors[c];
          median_energy_scalar_int_buffer.copyRowFrom(tc.walker_scalar_int_buffer, r);
          median_energy_scalar_real_buffer.copyRowFrom(tc.walker_scalar_real_buffer, r);
          median_energy_per_particle_real_buffer.copyRowFrom(tc.walker_per_particle_real_buffer, r);
        }
        n1        = n;
        previous_sample = sample_step;
      }
      n++;
    }
    energy_ranking.resize(0);
  }

  saveBuffersToHdf();
}


void WalkerTraceManager::saveBuffersToHdf()
{
  const RefList<WalkerTraceCollector>& run_collectors = active_collectors_;
  if (state.verbose)
    run_log() << "WalkerTraceManager::saveBuffersToHdf " << std::endl;
  WalkerTraceCollector& lead_collector = run_collectors[0];
  if (!hdf_layout_done)
  {
    lead_collector.walker_scalar_int_buffer.declareHdfLayout(*log_archive);
    lead_collector.walker_scalar_real_buffer.declareHdfLayout(*log_archive);
    if (dump_per_particle)
      lead_collector.walker_per_particle_real_buffer.declareHdfLayout(*log_archive);
    if (write_min_energy_data)
    {
      min_energy_scalar_int_buffer.declareHdfLayout(*log_archive);
      min_energy_scalar_real_buffer.declareHdfLayout(*log_archive);
      min_energy_per_particle_real_buffer.declareHdfLayout(*log_archive);
    }
    if (write_max_energy_data)
    {
      max_energy_scalar_int_buffer.declareHdfLayout(*log_archive);
      max_energy_scalar_real_buffer.declareHdfLayout(*log_archive);
      max_energy_per_particle_real_buffer.declareHdfLayout(*log_archive);
    }
    if (write_median_energy_data)
    {
      median_energy_scalar_int_buffer.declareHdfLayout(*log_archive);
      median_energy_scalar_real_buffer.declareHdfLayout(*log_archive);
      median_energy_per_particle_real_buffer.declareHdfLayout(*log_archive);
    }
    hdf_layout_done = true;
  }
  for (int ip = 0; ip < run_collectors.size(); ++ip)
  {
    WalkerTraceCollector& tc = run_collectors[ip];
    tc.walker_scalar_int_buffer.saveToHdf(*log_archive, lead_collector.walker_scalar_int_buffer.hdf_row_cursor);
    tc.walker_scalar_real_buffer.saveToHdf(*log_archive, lead_collector.walker_scalar_real_buffer.hdf_row_cursor);
    if (dump_per_particle)
      tc.walker_per_particle_real_buffer.saveToHdf(*log_archive, lead_collector.walker_per_particle_real_buffer.hdf_row_cursor);
  }
  if (write_min_energy_data)
  {
    min_energy_scalar_int_buffer.saveToHdf(*log_archive);
    min_energy_scalar_real_buffer.saveToHdf(*log_archive);
    min_energy_per_particle_real_buffer.saveToHdf(*log_archive);
  }
  if (write_max_energy_data)
  {
    max_energy_scalar_int_buffer.saveToHdf(*log_archive);
    max_energy_scalar_real_buffer.saveToHdf(*log_archive);
    max_energy_per_particle_real_buffer.saveToHdf(*log_archive);
  }
  if (write_median_energy_data)
  {
    median_energy_scalar_int_buffer.saveToHdf(*log_archive);
    median_energy_scalar_real_buffer.saveToHdf(*log_archive);
    median_energy_per_particle_real_buffer.saveToHdf(*log_archive);
  }
}


std::unique_ptr<WalkerTraceCollector> WalkerTraceManager::newTraceCollector() const
{
  if (state.verbose)
    run_log() << "WalkerTraceManager::newTraceCollector " << std::endl;
  return std::make_unique<WalkerTraceCollector>(state);
}


void WalkerTraceManager::beginRun(RefList<WalkerTraceCollector>&& run_collectors)
{
  if (!state.traces_active)
    return;

  ScopedWallTimer timer_handle(walker_trace_timers_[StopWatch::BEGIN_BLOCK]);

  active_collectors_ = std::move(run_collectors);
  if (active_collectors_.empty())
    throw std::runtime_error("BUG collectors are empty but walker logs are active");
  if (state.verbose)
    run_log() << "WalkerTraceManager::beginRun " << std::endl;
  verifyCollectors(active_collectors_);
  openOutput(active_collectors_);
}


void WalkerTraceManager::endRun()
{
  if (!state.traces_active)
    return;

  ScopedWallTimer timer_handle(walker_trace_timers_[StopWatch::END_RUN]);

  if (state.verbose)
    run_log() << "WalkerTraceManager::endRun " << std::endl;
  active_collectors_.clear();
  closeOutput();
}


void WalkerTraceManager::verifyCollectors(const RefList<WalkerTraceCollector>& run_collectors) const
{
  if (state.verbose)
    run_log() << "WalkerTraceManager::verifyCollectors" << std::endl;
  if (run_collectors.size() > 0)
  {
    auto layouts_agree           = true;
    WalkerTraceCollector& ref = run_collectors[0];
    for (int i = 0; i < run_collectors.size(); ++i)
    {
      WalkerTraceCollector& tc = run_collectors[i];
      layouts_agree &= tc.walker_scalar_int_buffer.hasSameColumns(ref.walker_scalar_int_buffer);
      layouts_agree &= tc.walker_scalar_real_buffer.hasSameColumns(ref.walker_scalar_real_buffer);
      layouts_agree &= tc.walker_per_particle_real_buffer.hasSameColumns(ref.walker_per_particle_real_buffer);
    }
    if (!layouts_agree)
    {
      throw std::runtime_error(
          "WalkerTraceManager::verifyCollectors  log buffer widths of collectors do not match\n  contiguous write is "
          "impossible\n  this was first caused by collectors contributing array logs from identical, but "
          "differently named, particlesets such as e, e2, e3 ... (fixed)\n  please check the WalkerTraceManager "
          "summaries printed above");
    }
  }
}


void WalkerTraceManager::openOutput(const RefList<WalkerTraceCollector>& run_collectors)
{
  if (state.verbose)
    run_log() << "WalkerTraceManager::openOutput " << std::endl;
  openHdfFile(run_collectors);
}


void WalkerTraceManager::closeOutput()
{
  if (state.verbose)
    run_log() << "WalkerTraceManager::closeOutput " << std::endl;
  closeHdfFile();
}


void WalkerTraceManager::openHdfFile(const RefList<WalkerTraceCollector>& run_collectors)
{
  if (state.verbose)
    run_log() << "WalkerTraceManager::openHdfFile " << std::endl;
  if (run_collectors.size() == 0)
    throw std::runtime_error("WalkerTraceManager::openHdfFile  no log collectors exist, cannot open file");
  int writer_count = mpi_context.size();
  int rank   = mpi_context.rank();
  std::array<char, 32> rank_suffix;
  std::string file_name = file_base;
  if (writer_count > 1)
  {
    int length{0};
    if (writer_count > 10000)
      length = std::snprintf(rank_suffix.data(), rank_suffix.size(), ".p%05d", rank);
    else if (writer_count > 1000)
      length = std::snprintf(rank_suffix.data(), rank_suffix.size(), ".p%04d", rank);
    else
      length = std::snprintf(rank_suffix.data(), rank_suffix.size(), ".p%03d", rank);
    if (length < 0)
      throw std::runtime_error("Error generating filename");
    file_name.append(rank_suffix.data(), length);
  }
  file_name += ".wlogs.h5";
  if (state.verbose)
    run_log() << "WalkerTraceManager::openHdfFile  opening logs hdf file " << file_name << std::endl;
  log_archive = std::make_unique<h5io_store>();
  bool created_ok = log_archive->create(file_name);
  if (!created_ok)
    throw std::runtime_error("WalkerTraceManager::openHdfFile  failed to open hdf file " + file_name);
}


void WalkerTraceManager::closeHdfFile()
{
  if (state.verbose)
    run_log() << "WalkerTraceManager::closeHdfFile " << std::endl;
  log_archive.reset();
}


}
