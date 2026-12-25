

#ifndef SIMLIB_TIMER_H
#define SIMLIB_TIMER_H

#include "MiscTools/TimeSource.h"

namespace simlib
{
struct StopWatch
{
  using TimeSource = std::chrono::system_clock;
  TimeSource::time_point start_stamp;
  inline StopWatch() { start_stamp = TimeSource::now(); }
  inline void reset_clock() { start_stamp = TimeSource::now(); }
  inline double elapsed() const
  {
    std::chrono::duration<double> elapsed = TimeSource::now() - start_stamp;
    return elapsed.count();
  }
};
}
#endif
