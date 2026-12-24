

#ifndef SIMLIB_WALL_TIMER_H
#define SIMLIB_WALL_TIMER_H

#include <string>
#include <algorithm>
#include <map>
#include "config.h"
#include "TimeSource.h"



#define USE_CALL_PATH_TIMERS

namespace simlib
{
template<class STOPWATCH>
class TimerRegistry;

enum timer_verbosities
{
  timer_verbosity_none,
  timing_level_coarse,
  timer_level_mid,
  timer_level_detailed,
  num_timer_verbosities
};

extern bool timer_stack_overflowed;

using timer_slot_t = unsigned char;

template<int N>
class CallPathKeyParam
{
public:

  union
  {
    long int raw_words[N];
    timer_slot_t packed_slots[sizeof(long int) * N / sizeof(timer_slot_t)];
  };

  static const int max_depth = sizeof(long int) * N;

  CallPathKeyParam() : level(0)
  {
    for (int j = 0; j < N; j++)
    {
      raw_words[j] = 0;
    }
  }

  int level;

  void push_slot(timer_slot_t c1)
  {
    packed_slots[level] = c1;
    if (level >= max_depth - 1)
    {
      timer_stack_overflowed = true;
    }
    else
    {
      level++;
    }
  }


  timer_slot_t get_id(int idx) const { return packed_slots[idx]; }

  bool operator==(const CallPathKeyParam& rhs)
  {
    bool all_equal = false;
    for (int j = 0; j < N; j++)
    {
      all_equal &= this->raw_words[j] == rhs.raw_words[j];
    }
    return all_equal;
  }

  bool operator<(const CallPathKeyParam& rhs) const
  {
    for (int j = 0; j < N; j++)
    {
      if (!(this->raw_words[j] == rhs.raw_words[j]))
      {
        return this->raw_words[j] < rhs.raw_words[j];
      }
    }
    return this->raw_words[N - 1] < rhs.raw_words[N - 1];
  }
};

using CallPathKey = CallPathKeyParam<2>;

template<class TIME_SOURCE>
class ClockTimer
{
protected:
  typename TIME_SOURCE::time_point start_stamp;
  double accumulated_time;
  long invocation_total;
  std::string name;
  bool active;
  timer_verbosities timer_verbosity;
  timer_slot_t timer_slot;
  TimerRegistry<ClockTimer<TIME_SOURCE>>* timer_owner;

public:
  void start();
  void grid_end_value();



  inline double get_accumulated() const { return accumulated_time; }
  inline long get_call_count() const { return invocation_total; }


  timer_slot_t get_id() const { return timer_slot; }

  void set_slot(timer_slot_t id) { timer_slot = id; }

  inline std::string get_name() const { return name; }

  inline void reset()
  {
    invocation_total  = 0;
    accumulated_time = 0.0;
  }

  ClockTimer(const std::string& timer_title,
            TimerRegistry<ClockTimer<TIME_SOURCE>>* registry_ptr,
            timer_verbosities stage_timer = timer_level_detailed)
      : accumulated_time(0.0),
        invocation_total(0),
        name(timer_title),
        active(true),
        timer_verbosity(stage_timer),
        timer_slot(0),
        timer_owner(nullptr)
  {
  }

  ClockTimer(const ClockTimer& o) = delete;

  void assign_label(const std::string& timer_title) { name = timer_title; }


  void set_active_by_verbosity(const timer_verbosities threshold);

  template<class TIME_SOURCE1>
  friend void set_accumulated_time(ClockTimer<TIME_SOURCE1>* timer_handle, double accumulated_time_input);

  template<class TIME_SOURCE1>
  friend void set_call_count(ClockTimer<TIME_SOURCE1>* timer_handle, long call_count_input);
};

using WallTimer  = ClockTimer<SystemClock>;
using SteppedTimer = ClockTimer<SteppedClock>;
extern template class ClockTimer<SystemClock>;
extern template class ClockTimer<SteppedClock>;

template<class STOPWATCH = WallTimer>
class TimedScope
{
public:
  TimedScope(STOPWATCH& t) : timer_handle(t) { timer_handle.start(); }

  TimedScope(const TimedScope&)                = delete;
  TimedScope& operator=(const TimedScope&)     = delete;
  TimedScope(TimedScope&&) noexcept            = default;
  TimedScope& operator=(TimedScope&&) noexcept = default;

  ~TimedScope() { timer_handle.grid_end_value(); }

private:
  STOPWATCH& timer_handle;
};

using ScopedWallTimer     = TimedScope<WallTimer>;
using ScopedSteppedTimer = TimedScope<SteppedTimer>;

}

#endif
