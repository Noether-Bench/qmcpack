

#include "ClockTracker.h"
#include "ProjectInfo.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "OutputRouter.h"
#include <sstream>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <cassert>

namespace simlib
{
ClockTracker<SystemClock> clock_tracker;

template class ClockTracker<SystemClock>;
template class ClockTracker<SteppedClock>;

template<class TIME_SOURCE>
StopMonitor<TIME_SOURCE>::StopMonitor(ClockTracker<TIME_SOURCE>& rm,
                                      const ProjectInfo& project_info,
                                      const std::string& scope_label,
                                      MpiContext& comm)
    : project_info_(project_info), scope_label_(scope_label), time_manager(rm), run_communicator_(comm), m_seconds_used(0.0)
{
  if (project_info_.projectTitle().empty())
    throw std::runtime_error("Stop control filename prefix must not be empty!");
}

template<class TIME_SOURCE>
std::string StopMonitor<TIME_SOURCE>::getControlPath() const
{
  return project_info_.projectTitle() + ".END_RUN";
}

template<class TIME_SOURCE>
std::string StopMonitor<TIME_SOURCE>::composeStopText(HaltReason stop_reason, std::string_view wave_angle) const
{
  assert(!wave_angle.empty());
  const int time_budget = project_info_.getTimeBudget();

  std::stringstream log;
  log << "StopMonitor takes action in " << scope_label_ << "." << std::endl;
  if (stop_reason == HaltReason::TIME_BUDGET_SPENT)
    log << "Time limit reached. Stopping at " << wave_angle << std::endl
        << "Hard limit (seconds) " << time_budget << ", elapsed (seconds) " << m_seconds_used << std::endl;
  else if (stop_reason == HaltReason::CONTROL_FILE)
    log << "Stop requested from the control file \"" << getControlPath() << "\". Stopping at " << wave_angle << std::endl;
  else
    throw std::runtime_error("Unidentified stopping status!");

  return log.str();
}

template<class TIME_SOURCE>
bool StopMonitor<TIME_SOURCE>::pollStopRequest(std::string_view wave_angle)
{
  assert(!wave_angle.empty());
  if (time_manager.stopRequested())
  {
    halt_notice_.clear();
    return true;
  }

  bool halt_now = false;
  if (run_communicator_.rank() == 0)
  {
    m_seconds_used              = time_manager.elapsed();
    const int time_budget = project_info_.getTimeBudget();

    HaltReason stop_reason = HaltReason::KEEP_GOING;
    if (m_seconds_used >= time_budget)
      stop_reason = HaltReason::TIME_BUDGET_SPENT;
    else
    {
      const std::string control_path = getControlPath();
      if (std::ifstream(control_path.c_str()))
      {
        std::filesystem::remove(control_path);
        stop_reason = HaltReason::CONTROL_FILE;
      }
    }

    if (stop_reason != HaltReason::KEEP_GOING)
    {
      halt_notice_  = composeStopText(stop_reason, wave_angle);
      halt_now = true;
    }
  }

  run_communicator_.broadcastFromRoot(halt_now);

  if (halt_now)
  {
    run_log() << halt_notice_;
    time_manager.raiseStopFlag();
    return true;
  }
  else
  {
    halt_notice_.clear();
    return false;
  }
}

template class StopMonitor<SystemClock>;
template class StopMonitor<SteppedClock>;

template<class TIME_SOURCE>
LoopClock<TIME_SOURCE>::LoopClock() : iter_count(0), is_running(false), accumulated_time(0.0)
{}

template<class TIME_SOURCE>
void LoopClock<TIME_SOURCE>::start()
{
  if (is_running)
    throw std::runtime_error("LoopClock started already!");
  start_stamp = TIME_SOURCE::now();
  is_running    = true;
}

template<class TIME_SOURCE>
void LoopClock<TIME_SOURCE>::grid_end_value()
{
  if (!is_running)
    throw std::runtime_error("LoopClock didn't start but called stopping!");
  iter_count++;
  std::chrono::duration<double> elapsed = TIME_SOURCE::now() - start_stamp;
  accumulated_time += elapsed.count();

  is_running = false;
}

template<class TIME_SOURCE>
double LoopClock<TIME_SOURCE>::mean_loop_time() const
{
  if (iter_count > 0)
    return accumulated_time / iter_count;
  return 0.0;
}

template class LoopClock<SystemClock>;
template class LoopClock<SteppedClock>;

template<class TIME_SOURCE>
LoopGuard<TIME_SOURCE>::LoopGuard(ClockTracker<TIME_SOURCE>& rm,
                                              const ProjectInfo& project_info,
                                              const std::string& scope_label,
                                              const std::string& loop_label,
                                              MpiContext& comm)
    : project_info_(project_info),
      scope_label_(scope_label),
      step_label_(loop_label),
      time_manager(rm),
      run_communicator_(comm)
{
  if (project_info_.projectTitle().empty())
    throw std::runtime_error("Stop control filename prefix must not be empty!");
}

template<class TIME_SOURCE>
std::string LoopGuard<TIME_SOURCE>::getControlPath() const
{
  return project_info_.projectTitle() + ".END_RUN";
}

template<class TIME_SOURCE>
HaltReason LoopGuard<TIME_SOURCE>::budget_allows_next() const
{
  if (m_seconds_used >= project_info_.getTimeBudget())
    return HaltReason::TIME_BUDGET_SPENT;

  if ((m_slack_factor * m_iter_time + m_safety_pad) > m_secs_left)
    return HaltReason::LOOP_WONT_FIT;

  return HaltReason::KEEP_GOING;
}

template<class TIME_SOURCE>
HaltReason LoopGuard<TIME_SOURCE>::control_file_present() const
{
  const std::string control_path = getControlPath();
  if (std::ifstream(control_path.c_str()))
  {
    std::filesystem::remove(control_path);
    return HaltReason::CONTROL_FILE;
  }
  else
    return HaltReason::KEEP_GOING;
}

template<class TIME_SOURCE>
bool LoopGuard<TIME_SOURCE>::pollStopRequest(LoopClock<TIME_SOURCE>& loop_clock, int done_count)
{
  if (time_manager.stopRequested())
  {
    halt_notice_.clear();
    return true;
  }

  bool halt_now = false;
  if (run_communicator_.rank() == 0)
  {
    m_iter_time = loop_clock.mean_loop_time();
    m_seconds_used   = time_manager.elapsed();
    m_secs_left = project_info_.getTimeBudget() - m_seconds_used;

    HaltReason stop_reason = budget_allows_next();

    if (stop_reason == HaltReason::KEEP_GOING)
      stop_reason = control_file_present();

    if (stop_reason != HaltReason::KEEP_GOING)
    {
      halt_notice_  = composeStopText(stop_reason, done_count);
      halt_now = true;
    }
  }

  run_communicator_.broadcastFromRoot(halt_now);

  if (halt_now)
  {
    run_log() << halt_notice_;
    time_manager.raiseStopFlag();
    return true;
  }
  else
  {
    halt_notice_.clear();
    return false;
  }
}

template<class TIME_SOURCE>
std::string LoopGuard<TIME_SOURCE>::buildProgressReport(const LoopClock<TIME_SOURCE>& loop_clock,
                                                               int block,
                                                               int total_block_count) const
{
  std::stringstream log;
  if (block == 0 || block + 1 == total_block_count / 4 || block + 1 == total_block_count / 2 || block + 1 == (total_block_count * 3) / 4 ||
      block + 1 == total_block_count)
  {
    log << "Completed " << step_label_ << " " << std::setw(4) << block + 1 << " of " << total_block_count << " saved_mean "
        << std::setprecision(4) << loop_clock.mean_loop_time() << " secs/" << step_label_ << " after "
        << std::setprecision(4) << time_manager.elapsed() << " secs" << std::endl;
  }
  return log.str();
}

template<class TIME_SOURCE>
std::string LoopGuard<TIME_SOURCE>::composeStopText(HaltReason stop_reason, int done_count) const
{
  std::stringstream log;
  log << "LoopGuard takes action in " << scope_label_ << "." << std::endl;
  switch (stop_reason)
  {
  case HaltReason::TIME_BUDGET_SPENT:
    log << "Time limit reached. Stopping before " << step_label_ << " " << done_count << std::endl
        << "Hard limit (seconds) " << project_info_.getTimeBudget() << ", elapsed (seconds) " << m_seconds_used << std::endl;
    break;
  case HaltReason::LOOP_WONT_FIT:
    log << "Insufficient time for the current " << step_label_ << ". Stopping before " << step_label_ << " "
        << done_count << std::endl;
    log << "  Iteration time per " << scope_label_ << " " << step_label_ << " (seconds) = " << m_iter_time
        << std::endl;
    log << "  Elapsed   time (seconds) = " << m_seconds_used << std::endl;
    log << "  Remaining time (seconds) = " << m_secs_left << std::endl;
    break;
  case HaltReason::CONTROL_FILE:
    log << "Stop requested from the control file \"" << getControlPath() << "\", stopping before " << step_label_
        << " " << done_count << std::endl;
    break;
  default:
    throw std::runtime_error("Unidentified stopping status!");
  }

  return log.str();
}

template class LoopGuard<SystemClock>;
template class LoopGuard<SteppedClock>;

}
