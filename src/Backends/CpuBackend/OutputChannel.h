


#ifndef OUTPUTCHANNEL_H
#define OUTPUTCHANNEL_H

#include <fstream>
#include <memory>
#include <iostream>


class OutputChannel
{
public:
  OutputChannel(std::ostream* target_stream);

  OutputChannel(const OutputChannel& in) = delete;
  OutputChannel& operator=(const OutputChannel& in) = delete;

  std::ostream& activeStream(const std::string& tag = "") { return *activeDest; }

  void setOutputTarget(std::ostream* target_stream);

  void flush();

  void pause();

  void unmute();

  bool isEnabled() const { return activeDest != &discardSink; }

  void sendToFile(const std::string& shard_path);

  void shareStreamWith(OutputChannel& info);

  void muteOutput();

private:
  bool streamsConsistent() const { return activeDest == configuredDest || activeDest == &discardSink; }

  std::ostream* activeDest;

  std::ostream* configuredDest;

  std::ostream discardSink;

  std::unique_ptr<std::ofstream> ownedFile;
};

template<class T>
inline OutputChannel& operator<<(OutputChannel& o, const T& val)
{
  o.activeStream() << val;
  return o;
}


#endif
