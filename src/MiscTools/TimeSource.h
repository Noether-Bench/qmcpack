

#ifndef SIMLIB_CLOCK_H
#define SIMLIB_CLOCK_H

#include <stddef.h>
#include <chrono>

namespace simlib
{

using SystemClock = std::chrono::system_clock;


class SteppedClock
{
public:
  using duration   = std::chrono::nanoseconds;
  using rep        = duration::rep;
  using period     = duration::period;
  using time_point = std::chrono::time_point<SteppedClock>;
  static time_point now() noexcept
  {
    stepped_clock_value += stepped_clock_increment;
    return stepped_clock_value;
  }

  static time_point stepped_clock_value;
  static duration stepped_clock_increment;
};

}
#endif
