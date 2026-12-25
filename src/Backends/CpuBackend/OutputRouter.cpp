

#include "OutputRouter.h"


OutputChannel summaryChannel(&std::cout);
OutputChannel logChannel(&std::cout);
OutputChannel errorChannel(&std::cerr);
OutputChannel debugChannel(&std::cout);

OutputControl outputControl(LogLevel::VERBOSE);


void OutputControl::setLogLevel(LogLevel level)
{
  global_log_level = level;
  if (isEnabled(LogLevel::DEBUG))
  {
    summaryChannel.unmute();
    logChannel.unmute();
    debugChannel.unmute();
  }
  else if (isEnabled(LogLevel::VERBOSE))
  {
    summaryChannel.unmute();
    logChannel.unmute();
    debugChannel.pause();
  }
  else if (isEnabled(LogLevel::LOW))
  {
    summaryChannel.unmute();
    logChannel.pause();
    debugChannel.pause();
  }
}

bool OutputControl::isEnabled(LogLevel level) const { return level <= global_log_level; }

void OutputControl::pause()
{
  summaryChannel.pause();
  logChannel.pause();
}

void OutputControl::unmute()
{
  summaryChannel.unmute();
  logChannel.unmute();
}

void OutputControl::muteOutput()
{
  summaryChannel.muteOutput();
  logChannel.muteOutput();
  errorChannel.muteOutput();
  debugChannel.muteOutput();
}
