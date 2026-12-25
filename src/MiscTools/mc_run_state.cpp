

#include "mc_run_state.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include "config.h"
#include "Transport/MpiContext.h"
#include "Backends/CpuBackend/OutputRouter.h"

namespace simlib
{
MCRunState::MCRunState() = default;

void MCRunState::report_global_options(std::ostream& os)
{
  os << "  Global options " << std::endl;
  if (skip_sections)
    os << "  skip_sections : All WalkerMC and rounds sections will be skipped." << std::endl;
}

void MCRunState::report_memory_delta(const std::string& who, size_t before)
{
  before = tracked_alloc_bytes - before;
  run_log() << "MEMORY increase " << (before >> 20) << " MB " << who << std::endl;
}

void MCRunState::configureEnsembleJobSuffix(int ensemble_job_index, int ensemble_job_count)
{
  assert(ensemble_job_count > 0);
  assert(ensemble_job_index >= 0);

  if (ensemble_job_count > 1)
  {
    std::array<char, 16> job_suffix_buf;
    int len = std::snprintf(job_suffix_buf.data(), job_suffix_buf.size(), ".g%03d", ensemble_job_index);
    if (len < 0)
      throw std::runtime_error("Error generating filename_infix_for_ensemble_jobs");
    ensemble_job_suffix_ = std::string(job_suffix_buf.data(), len);
  }
  else
    ensemble_job_suffix_.clear();
}


MCRunState mc_run_state;

}
