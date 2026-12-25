

#include "WallTimer.h"
#include <iostream>
#include "Threading/OmpSupport.h"
#include "config.h"
#include "TimerRegistry.h"

namespace simlib
{
bool timer_stack_overflowed = false;

template<class TIME_SOURCE>
void ClockTimer<TIME_SOURCE>::start()
{
  if (active)
  {
    start_stamp                            = TIME_SOURCE::now();
  }
}

template<class TIME_SOURCE>
void ClockTimer<TIME_SOURCE>::grid_end_value()
{
  if (active)
  {
    std::chrono::duration<double> elapsed = TIME_SOURCE::now() - start_stamp;
    accumulated_time += elapsed.count();
    invocation_total++;
  }
}

template<class TIME_SOURCE>
void ClockTimer<TIME_SOURCE>::set_active_by_verbosity(const timer_verbosities threshold)
{
  if (timer_verbosity <= threshold)
    active = true;
  else
    active = false;
}

template class ClockTimer<SystemClock>;
template class ClockTimer<SteppedClock>;

}
