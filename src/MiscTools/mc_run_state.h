

#ifndef SIMLIB_GLOBAL_OBJECTS_H
#define SIMLIB_GLOBAL_OBJECTS_H

#include <ostream>
#include <string>

namespace simlib
{
struct MCRunState
{
  size_t tracked_alloc_bytes{0};
  int mc_section_count{0};
  bool build_from_density{false};
  bool skip_sections{false};
  bool performs_output{true};

  MCRunState();
  void report_global_options(std::ostream& os);
  void report_memory_delta(const std::string& who, size_t before);


  void configureEnsembleJobSuffix(int ensemble_job_index, int ensemble_job_count);

  const std::string& ensemble_file_tag() const noexcept { return ensemble_job_suffix_; }

private:
  std::string ensemble_job_suffix_;
};

extern MCRunState mc_run_state;

}

#endif
