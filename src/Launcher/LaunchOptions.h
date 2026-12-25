
#ifndef SIMLIB_LAUNCH_OPTIONS_H
#define SIMLIB_LAUNCH_OPTIONS_H

#include <string>
#include <vector>
#include <optional>
#include <ostream>
#include "Backends/CpuBackend/OutputRouter.h"

namespace simlib
{

class LaunchOptions
{
public:
  LaunchOptions() = default;

  void read_arguments(int arg_count, char** arg_values);

  bool get_trace_enabled() const noexcept { return debug_mode_; }

  bool get_check_only() const noexcept { return check_only_; }

  bool get_quiet() const noexcept { return quiet_; }

  bool get_show_help() const noexcept { return show_help_; }

  bool get_show_version() const noexcept { return show_version_; }

  bool is_info_request() const noexcept { return show_help_ || show_version_; }

  bool get_timing_enabled() const noexcept { return timing_enabled_; }

  const std::string& get_timing_level() const noexcept { return timing_level_; }

  const std::optional<LogLevel>& get_log_level() const noexcept { return log_level_; }

  const std::optional<int>& get_virtual_ranks() const noexcept { return virtual_ranks_; }

  const std::vector<std::string>& get_input_files() const noexcept { return input_files_; }

  void print_banner(std::ostream& os) const;

private:
  bool debug_mode_{false};
  bool check_only_{false};
  bool quiet_{false};
  bool show_help_{false};
  bool show_version_{false};
  bool timing_enabled_{false};
  std::string timing_level_;
  std::optional<LogLevel> log_level_;
  std::optional<int> virtual_ranks_;
  std::vector<std::string> input_files_;
};

}

class MpiContext;

namespace simlib
{

struct MCRunState;

void setupMCState(const LaunchOptions& options, const MpiContext& comm, MCRunState& mc_state);

}

#endif
