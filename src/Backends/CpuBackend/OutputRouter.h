

#ifndef OUTPUTCONTROL_H
#define OUTPUTCONTROL_H

#include "OutputChannel.h"


enum class LogLevel
{
  LOW,
  VERBOSE,
  DEBUG
};

extern OutputChannel summaryChannel;
extern OutputChannel logChannel;
extern OutputChannel errorChannel;
extern OutputChannel debugChannel;

class OutputControl
{
  LogLevel global_log_level;

public:
  OutputControl(LogLevel level = LogLevel::LOW) { setLogLevel(level); }

  void setLogLevel(LogLevel level);

  bool isEnabled(LogLevel level) const;

  bool debugOutputEnabled() const { return isEnabled(LogLevel::DEBUG); }

  bool highOutputEnabled() const { return isEnabled(LogLevel::VERBOSE); }

  void pause();

  void unmute();

  void muteOutput();
};

extern OutputControl outputControl;

namespace simlib
{
inline std::ostream& run_summary() { return summaryChannel.activeStream(); }

inline std::ostream& run_log() { return logChannel.activeStream(); }

inline std::ostream& run_error_stream() { return errorChannel.activeStream() << "MCSIM ERROR "; }

inline std::ostream& run_warning() { return logChannel.activeStream() << "MCSIM WARNING "; }

inline std::ostream& run_debug_stream() { return debugChannel.activeStream(); }

#define run_debug                        \
  if (!outputControl.debugOutputEnabled()) {} \
  else                                   \
    run_debug_stream

};

#endif
