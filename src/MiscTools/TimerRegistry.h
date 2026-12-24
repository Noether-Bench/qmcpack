

#ifndef SIMLIB_TIMER_REGISTRY_H
#define SIMLIB_TIMER_REGISTRY_H

#include <vector>
#include <string>
#include <mutex>
#include <map>
#include <stdexcept>
#include <memory>
#include <type_traits>
#include "WallTimer.h"
#include "config.h"
#include "libxml/tree.h"


class MpiContext;
struct XmlDocument;

namespace simlib
{
template<class STOPWATCH>
class TimerRegistry
{
private:
  std::vector<std::unique_ptr<STOPWATCH>> owned_timers_;
  std::mutex storage_mutex_;
  std::vector<STOPWATCH*> OpenTimerStack;
  timer_verbosities level_cutoff_;
  timer_slot_t next_timer_id;
  bool id_space_full;
  std::map<timer_slot_t, std::string> id_to_label;
  std::map<std::string, timer_slot_t> label_to_id;

  void assignTimerId(STOPWATCH& t);

  void emit_flat_report(MpiContext& comm);
  void emit_stack_report(MpiContext& comm);

public:

  TimerRegistry() : level_cutoff_(timing_level_coarse), next_timer_id(1), id_space_full(false)
  {
  }

  STOPWATCH* allocTimer(const std::string& timer_title, timer_verbosities stage_timer = timer_level_detailed);

  void open_timer(STOPWATCH* t);

  void close_timer(STOPWATCH* t);

  STOPWATCH* active_timer()
  {
    STOPWATCH* current = nullptr;
    if (OpenTimerStack.size() > 0)
      current = OpenTimerStack.back();

    return current;
  }

  void set_timer_cutoff(const timer_verbosities threshold);
  void set_timer_cutoff(const std::string& threshold);
  std::string get_timing_threshold_text() const;


  void reset();
  void print(MpiContext& comm);

  using labelIndex_t = std::map<std::string, int>;
  using secondsVec_t = std::vector<double>;
  using hitCounts_t = std::vector<long>;
  using pathList_t    = std::vector<std::string>;

  struct FlatStats
  {
    labelIndex_t labelIndex;
    secondsVec_t secondsIncl;
    hitCounts_t hitCounts;
  };

  struct StackStats
  {
    pathList_t names;
    labelIndex_t labelIndex;
    secondsVec_t secondsIncl;
    secondsVec_t secondsExcl;
    hitCounts_t hitCounts;
  };

  void gather_flat_stats(MpiContext& comm, FlatStats& p);

  void gather_stack_stats(MpiContext& comm, StackStats& p);

  void write_timer_report(MpiContext& comm, XmlDocument& doc, xmlNodePtr root);

  void resolve_path_from_key(const CallPathKey& key, std::string& name);
};

extern template class TimerRegistry<WallTimer>;
extern template class TimerRegistry<SteppedTimer>;

TimerRegistry<WallTimer>& getGlobalRegistry();

WallTimer& allocGlobalTimer(const std::string& timer_title, timer_verbosities requested_level = timer_level_detailed);


template<class T>
struct TimerIdLabel_t
{
  T id;
  const std::string name;
};

template<class T>
using TimerLabelList_t = std::vector<TimerIdLabel_t<T>>;

template<class STOPWATCH>
class TimerGroup : public std::vector<std::reference_wrapper<STOPWATCH>>
{
public:
  template<class T>
  TimerGroup(TimerRegistry<STOPWATCH>& timer_owner,
            const TimerLabelList_t<T>& label_list,
            timer_verbosities timer_verbosity = timer_level_detailed)
  {
    this->reserve(label_list.size());
    for (std::size_t i = 0; i < label_list.size(); i++)
    {
      if (i != static_cast<std::underlying_type_t<T>>(label_list[i].id))
        throw std::runtime_error("Mismatch between index and enumeration");
      this->push_back(*timer_owner.allocTimer(label_list[i].name, timer_verbosity));
    }
  }
};

using TimerGroup_t = TimerGroup<WallTimer>;

}
#endif
