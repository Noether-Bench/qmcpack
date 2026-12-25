

#include "OutputChannel.h"
#include <fstream>
#include <cassert>

OutputChannel::OutputChannel(std::ostream* target_stream)
    : activeDest(target_stream), configuredDest(target_stream), discardSink(nullptr)
{
  if (target_stream == nullptr)
    activeDest = configuredDest = &discardSink;
}

void OutputChannel::setOutputTarget(std::ostream* target_stream)
{
  if (configuredDest == target_stream)
    return;
  assert(streamsConsistent());
  if (target_stream == nullptr)
    configuredDest = &discardSink;
  else
    configuredDest = target_stream;
  if (activeDest != &discardSink)
    activeDest = configuredDest;
  ownedFile.reset();
  assert(streamsConsistent());
}

void OutputChannel::flush() { configuredDest->flush(); }

void OutputChannel::pause()
{
  assert(streamsConsistent());
  activeDest = &discardSink;
}

void OutputChannel::unmute()
{
  assert(streamsConsistent());
  activeDest = configuredDest;
}

void OutputChannel::muteOutput()
{
  assert(streamsConsistent());
  activeDest = configuredDest = &discardSink;
  ownedFile.reset();
}

void OutputChannel::sendToFile(const std::string& shard_path)
{
  assert(streamsConsistent());
  ownedFile   = std::make_unique<std::ofstream>(shard_path);
  configuredDest = ownedFile.get();
  if (activeDest != &discardSink)
    activeDest = configuredDest;
  assert(streamsConsistent());
}

void OutputChannel::shareStreamWith(OutputChannel& info)
{
  if (this == &info)
    return;
  assert(streamsConsistent());
  configuredDest = info.configuredDest;
  if (activeDest != &discardSink)
    activeDest = configuredDest;
  ownedFile.reset();
  assert(streamsConsistent());
}
