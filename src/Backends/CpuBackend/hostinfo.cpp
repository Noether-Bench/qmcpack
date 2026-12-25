

#include "hostinfo.h"
#include <iomanip>
#include <string>
#include <sstream>
#include <stdexcept>
using std::string;
#include <time.h>
#include <sys/utsname.h>

string localNodeName()
{
  utsname unamebuf;
  uname(&unamebuf);
  return std::string(unamebuf.nodename);
}

string currentTimestamp()
{
  time_t now;
  time(&now);
  return ctime(&now);
}

string currentTimestamp(const char* format)
{
  time_t now;
  time(&now);
  tm local_time_fields;
  if (!localtime_r(&now, &local_time_fields))
    throw std::runtime_error("Could not determine local time");
  std::ostringstream result;
  if (!(result << std::put_time(&local_time_fields, format)))
    throw std::runtime_error("Could not format local time");
  return result.str();
}

#ifdef __linux__
#include <sys/sysinfo.h>
#include <sys/resource.h>
#endif

size_t availablememory()
{
#ifdef __linux__
  struct sysinfo si;
  sysinfo(&si);
  si.freeram += si.bufferram;
  return si.freeram;
#else
  return 0;
#endif
}

size_t peakresidentkb()
{
#ifdef __linux__
  struct rusage RU;
  getrusage(RUSAGE_SELF, &RU);
  return RU.ru_maxrss;
#else
  return 0;
#endif
}
