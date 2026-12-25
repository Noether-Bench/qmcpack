

#include "TimerRegistry.h"
#include <limits>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <libxml/xmlwriter.h>
#include "ConfigDefs.h"
#include "Threading/OmpSupport.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "CoreData/XmlDocWrapper.h"
#include "StringHelpers.hpp"

namespace simlib
{
namespace
{
const std::array<std::string, num_timer_verbosities> level_labels = {"none", "coarse", "medium", "fine"};

const char SCOPE_PATH_DELIM = '/';

std::unique_ptr<TimerRegistry<WallTimer>> global_registry;

int path_depth(const std::string& scope_path)
{
  int level = 0;
  for (int i = 0; i < scope_path.length(); i++)
    if (scope_path[i] == SCOPE_PATH_DELIM)
      level++;

  return level;
}

std::string last_segment(const std::string& scope_path)
{
  int pos = scope_path.find_last_of(SCOPE_PATH_DELIM);
  if (pos == std::string::npos)
    return scope_path;

  return scope_path.substr(pos + 1, scope_path.length() - pos);
}

void pad_to_width(const std::string& in, std::string& out, std::size_t col_width)
{
  out = in;
  if (out.size() < col_width)
    out.resize(col_width, ' ');
}
}

TimerRegistry<WallTimer>& getGlobalRegistry()
{
  if (!global_registry)
    global_registry = std::make_unique<TimerRegistry<WallTimer>>();
  return *global_registry;
}

WallTimer& allocGlobalTimer(const std::string& timer_title, timer_verbosities requested_level)
{ return *getGlobalRegistry().allocTimer(timer_title, requested_level); }

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::assignTimerId(STOPWATCH& t)
{
  if (t.get_name().find(SCOPE_PATH_DELIM) != std::string::npos)
    run_log() << "Warning: Timer name (" << t.get_name() << ") should not contain the character "
              << SCOPE_PATH_DELIM << std::endl;

  if (label_to_id.find(t.get_name()) == label_to_id.end())
  {
    t.set_slot(next_timer_id);
    id_to_label[t.get_id()]      = t.get_name();
    label_to_id[t.get_name()] = t.get_id();
    if (next_timer_id >= std::numeric_limits<timer_slot_t>::max())
    {
      id_space_full = true;
      run_log() << "Number of driver_timers exceeds limit (" << static_cast<int>(std::numeric_limits<timer_slot_t>::max())
                << ").   Adjust timer_slot_t in WallTimer.h and recompile." << std::endl;
    }
    else
      next_timer_id++;
  }
  else
    t.set_slot(label_to_id[t.get_name()]);

  t.set_active_by_verbosity(level_cutoff_);
}

template<class STOPWATCH>
STOPWATCH* TimerRegistry<STOPWATCH>::allocTimer(const std::string& timer_title, timer_verbosities stage_timer)
{
  STOPWATCH* t = nullptr;
  {
    const std::lock_guard<std::mutex> lock(storage_mutex_);
    owned_timers_.push_back(std::make_unique<STOPWATCH>(timer_title, this, stage_timer));
    t = owned_timers_.back().get();
    assignTimerId(*t);
  }
  return t;
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::open_timer(STOPWATCH* t)
{
  if (t == active_timer())
  {
    std::cerr << "StopWatch " << t->get_name()
              << " instance is already at the top of the stack. "
                 "start() is being called again. This often happens when grid_end_value() is not paired properly with start(). "
              << "ScopedWallTimer uses RAII and manages timer start/grid_end_value more safely." << std::endl;
    throw std::runtime_error("TimerRegistry open_timer error!");
  }
  else
    OpenTimerStack.push_back(t);
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::close_timer(STOPWATCH* t)
{
  STOPWATCH* top_timer = active_timer();
  if (top_timer == nullptr)
  {
    std::cerr << "Timer stack pop failed on an empty stack! Requested \"" << t->get_name() << "\"." << std::endl;
    throw std::runtime_error("TimerRegistry close_timer error!");
  }
  else if (t != top_timer)
  {
    std::cerr << "Timer stack pop not matching push! "
              << "Expecting \"" << t->get_name() << "\" but \"" << top_timer->get_name() << "\" is on the top."
              << std::endl;
    throw std::runtime_error("TimerRegistry close_timer error!");
  }
  else
    OpenTimerStack.pop_back();
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::reset()
{
  for (int i = 0; i < owned_timers_.size(); i++)
    owned_timers_[i]->reset();
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::set_timer_cutoff(const timer_verbosities threshold)
{
  level_cutoff_ = threshold;
  for (int i = 0; i < owned_timers_.size(); i++)
    owned_timers_[i]->set_active_by_verbosity(level_cutoff_);
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::set_timer_cutoff(const std::string& threshold)
{
  const auto it = std::find(level_labels.begin(), level_labels.end(), threshold);
  if (it != level_labels.end())
    set_timer_cutoff(static_cast<timer_verbosities>(std::distance(level_labels.begin(), it)));
  else
  {
    std::cerr << "Unknown timer level: " << threshold << " , current level: " << level_labels[level_cutoff_]
              << std::endl;
  }
}

template<class STOPWATCH>
std::string TimerRegistry<STOPWATCH>::get_timing_threshold_text() const
{ return level_labels[level_cutoff_]; }


template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::gather_flat_stats(MpiContext& comm, FlatStats& p)
{
  for (int i = 0; i < owned_timers_.size(); ++i)
  {
    STOPWATCH& timer_handle = *owned_timers_[i];
    labelIndex_t::iterator it(p.labelIndex.find(timer_handle.get_name()));
    if (it == p.labelIndex.end())
    {
      int ind                      = p.labelIndex.size();
      p.labelIndex[timer_handle.get_name()] = ind;
      p.secondsIncl.push_back(timer_handle.get_accumulated());
      p.hitCounts.push_back(timer_handle.get_call_count());
    }
    else
    {
      int ind = (*it).second;
      p.secondsIncl[ind] += timer_handle.get_accumulated();
      p.hitCounts[ind] += timer_handle.get_call_count();
    }
  }

  comm.reduce_across_ranks(p.secondsIncl);
  comm.reduce_across_ranks(p.hitCounts);
}

struct StatsTotals
{
  double time;
  double invocations;

  StatsTotals& operator+=(const StatsTotals& pd)
  {
    time += pd.time;
    invocations += pd.invocations;
    return *this;
  }
};

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::resolve_path_from_key(const CallPathKey& key, std::string& scope_path)
{
  for (int i = 0; i < CallPathKey::max_depth; i++)
  {
    std::string& name_slot = id_to_label[key.get_id(i)];
    if (key.get_id(i) == 0)
      break;
    if (i > 0)
      scope_path += SCOPE_PATH_DELIM;

    scope_path += name_slot;
  }
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::gather_stack_stats(MpiContext& comm, StackStats& p)
{
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::print(MpiContext& comm)
{
  if (level_cutoff_ <= timer_verbosity_none)
    return;
  run_log() << std::endl;
  run_log() << "Use --enable-driver_timers=<value> command line option to increase or decrease level of timing information"
            << std::endl;
  if (comm.rank() == 0)
    run_log() << "\nFlat profile" << std::endl;
  emit_flat_report(comm);
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::emit_flat_report(MpiContext& comm)
{
  FlatStats p;

  gather_flat_stats(comm, p);

  if (comm.rank() == 0)
  {
#pragma omp masked
    {
      std::map<std::string, int>::iterator it(p.labelIndex.begin()), term_stop_iter(p.labelIndex.end());
      while (it != term_stop_iter)
      {
        int i = (*it).second;
        run_log() << renderFormatted("%-40s  %9.4f  %13ld  %16.9f  %12.6f STOPWATCH\n", (*it).first.c_str(), p.secondsIncl[i],
                                  p.hitCounts[i],
                                  p.secondsIncl[i] /
                                      (static_cast<double>(p.hitCounts[i]) + std::numeric_limits<double>::epsilon()),
                                  p.secondsIncl[i] / static_cast<double>(omp_get_max_threads() * comm.size()));
        ++it;
      }
    }
  }
}


template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::emit_stack_report(MpiContext& comm)
{
  StackStats p;

  gather_stack_stats(comm, p);

  if (comm.rank() == 0)
  {
    if (timer_stack_overflowed)
    {
      run_warning() << "Maximum stack level (" << CallPathKey::max_depth << ") exceeded.  Results may be incorrect."
                    << std::endl;
      run_warning() << "Adjust CallPathKey in WallTimer.h and recompile." << std::endl;
    }

    int indent_width   = 2;
    std::size_t longest_label_len = 0;
    for (int i = 0; i < p.names.size(); i++)
    {
      std::string scope_path = p.names[i];
      int level              = path_depth(scope_path);
      std::string name       = last_segment(scope_path);
      std::size_t name_len   = name.size() + indent_width * level;
      longest_label_len           = std::max(name_len, longest_label_len);
    }

    std::string name_slot;
    pad_to_width("StopWatch", name_slot, longest_label_len);

    run_log() << renderFormatted("%s  %-9s  %-9s  %-10s  %-13s\n", name_slot.c_str(), "Inclusive_time", "Exclusive_time",
                              "Calls", "Time_per_call");

    for (int i = 0; i < p.names.size(); i++)
    {
      std::string scope_path = p.names[i];
      int level              = path_depth(scope_path);
      std::string name       = last_segment(scope_path);
      std::string indent_pad(indent_width * level, ' ');
      std::string indented_label = indent_pad + name;
      std::string padded_label;
      pad_to_width(indented_label, padded_label, longest_label_len);
      run_log() << renderFormatted("%s  %9.4f  %9.4f  %13ld  %16.9f\n", padded_label.c_str(), p.secondsIncl[i],
                                p.secondsExcl[i], p.hitCounts[i],
                                p.secondsIncl[i] /
                                    (static_cast<double>(p.hitCounts[i]) + std::numeric_limits<double>::epsilon()));
    }
  }
}

template<class STOPWATCH>
void TimerRegistry<STOPWATCH>::write_timer_report(MpiContext& comm, XmlDocument& doc, xmlNodePtr root)
{
#if defined(PROFILE_TIMERS_ON) && defined(USE_CALL_PATH_TIMERS)
  StackStats p;

  gather_stack_stats(comm, p);

  if (comm.rank() == 0)
  {
    xmlNodePtr report_root = doc.appendNode(root, "timing");
    doc.appendNode(report_root, "max_stack_level_exceeded", timer_stack_overflowed ? "yes" : "no");
    doc.appendNode(report_root, "id_space_full", id_space_full ? "yes" : "no");
    std::vector<xmlNodePtr> xml_stack;
    xml_stack.push_back(report_root);
    xmlNodePtr tree_cursor = report_root;

    for (int i = 0; i < p.names.size(); i++)
    {
      std::string scope_path = p.names[i];
      int level              = path_depth(scope_path);
      std::string name       = last_segment(scope_path);

      std::string indent_pad(2 * level, ' ');

      xmlNodePtr timer_handle = doc.appendNode(tree_cursor, "timer_handle");
      doc.appendNode(timer_handle, "name", name);
      doc.appendNode(timer_handle, "time_incl", p.secondsIncl[i]);
      doc.appendNode(timer_handle, "time_excl", p.secondsExcl[i]);
      doc.appendNode(timer_handle, "invocations", p.hitCounts[i]);

      int upcoming_depth = level;
      if (i + 1 < p.names.size())
        upcoming_depth = path_depth(p.names[i + 1]);

      if (upcoming_depth > level)
      {
        xmlNodePtr child_node = doc.appendNode(timer_handle, "includes");
        xml_stack.push_back(child_node);
        tree_cursor = child_node;
      }
      if (upcoming_depth < level)
        for (int j = 0; j < level - upcoming_depth; j++)
        {
          xml_stack.pop_back();
          tree_cursor = xml_stack.back();
        }
    }
  }

#endif
}

template class TimerRegistry<WallTimer>;
template class TimerRegistry<SteppedTimer>;

}
