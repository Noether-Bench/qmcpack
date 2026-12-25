

#ifndef SIMLIB_RUNTIME_MANAGER_H
#define SIMLIB_RUNTIME_MANAGER_H

#include "MiscTools/TimeSource.h"
#include <string>
#include <string_view>

class MpiContext;

namespace simlib
{
template<class TIME_SOURCE = SystemClock>
class ClockTracker
{
public:
  inline double elapsed() const
  {
    std::chrono::duration<double> elapsed = TIME_SOURCE::now() - start_stamp;
    return elapsed.count();
  }
  ClockTracker() : start_stamp(TIME_SOURCE::now()), need_to_halt_(false) {}

  bool stopRequested() const { return need_to_halt_; }

  void raiseStopFlag() { need_to_halt_ = true; }

private:
  const typename TIME_SOURCE::time_point start_stamp;
  bool need_to_halt_{false};
};

extern ClockTracker<SystemClock> clock_tracker;

extern template class ClockTracker<SystemClock>;
extern template class ClockTracker<SteppedClock>;

enum class HaltReason
{
  KEEP_GOING,
  TIME_BUDGET_SPENT,
  LOOP_WONT_FIT,
  CONTROL_FILE,
};

class ProjectInfo;

template<class TIME_SOURCE = SystemClock>
class StopMonitor
{
  const ProjectInfo& project_info_;
  const std::string scope_label_;
  ClockTracker<TIME_SOURCE>& time_manager;
  MpiContext& run_communicator_;

  double m_seconds_used{0.0};
  std::string halt_notice_;

  std::string getControlPath() const;

  std::string composeStopText(HaltReason stop_reason, std::string_view wave_angle) const;

public:
  StopMonitor(ClockTracker<TIME_SOURCE>& rm,
                 const ProjectInfo& project_info,
                 const std::string& scope_label,
                 MpiContext& comm);

  bool pollStopRequest(std::string_view wave_angle);

  const std::string& get_halt_notice() const { return halt_notice_; }
};

extern template class StopMonitor<SystemClock>;
extern template class StopMonitor<SteppedClock>;

template<class TIME_SOURCE = SystemClock>
class LoopClock
{
public:
  LoopClock();
  void start();
  void grid_end_value();
  double mean_loop_time() const;

private:
  int iter_count;
  bool is_running;
  typename TIME_SOURCE::time_point start_stamp;
  double accumulated_time;
};

extern template class LoopClock<SystemClock>;
extern template class LoopClock<SteppedClock>;

template<class TIME_SOURCE = SystemClock>
class LoopGuard
{
  const ProjectInfo& project_info_;
  const std::string scope_label_;
  const std::string step_label_;
  double m_safety_pad{30.0};
  double m_slack_factor{1.1};
  double m_iter_time{0.0};
  double m_seconds_used{0.0};
  double m_secs_left{0.0};
  ClockTracker<TIME_SOURCE>& time_manager;
  MpiContext& run_communicator_;

  std::string halt_notice_;

  std::string getControlPath() const;

  HaltReason budget_allows_next() const;

  HaltReason control_file_present() const;

  std::string composeStopText(HaltReason stop_reason, int done_count) const;

public:
  LoopGuard(ClockTracker<TIME_SOURCE>& rm,
                     const ProjectInfo& project_info,
                     const std::string& scope_label,
                     const std::string& loop_label,
                     MpiContext& comm);

  bool pollStopRequest(LoopClock<TIME_SOURCE>& loop_clock, int done_count);

  std::string buildProgressReport(const LoopClock<TIME_SOURCE>& loop_clock, int block, int total_block_count) const;

  const std::string& get_halt_notice() const { return halt_notice_; }
  void set_safety_pad(double safety_pad) { m_safety_pad = safety_pad; }
  void set_slack_factor(double slack_factor) { m_slack_factor = slack_factor; }
};

extern template class LoopGuard<SystemClock>;
extern template class LoopGuard<SteppedClock>;

}
#endif
