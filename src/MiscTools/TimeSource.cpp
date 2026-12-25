

#include "TimeSource.h"

namespace simlib
{

SteppedClock::time_point SteppedClock::stepped_clock_value   = SteppedClock::time_point();
SteppedClock::duration SteppedClock::stepped_clock_increment = std::chrono::seconds(1);

}
