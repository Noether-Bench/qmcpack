


#ifndef SIMLIB_TRACESCOPELOG_H
#define SIMLIB_TRACESCOPELOG_H

#include "Backends/CpuBackend/OutputRouter.h"
#include "Transport/MpiContext.h"
#include "MiscTools/StopWatch.h"
#include "CoreData/CoreElementBase.h"

namespace simlib
{
class ScopeTracer
{
public:
  inline ScopeTracer(const std::string& cname, const std::string& shard_path)
      : HandlerName(cname), MethodName(shard_path), DebugStreamRef(debugChannel)
  {
    if (OutputEnabled)
    {
      DebugStreamRef << "  " << HandlerName << "::" << MethodName << '\n';
      DebugStreamRef.flush();
    }
  }

  inline ~ScopeTracer()
  {
    DebugStreamRef.flush();
  }

  inline void flush()
  {
    if (OutputEnabled)
    {
      DebugStreamRef << '\n';
      DebugStreamRef.flush();
    }
  }

  inline void warning(const std::string& msg) { DebugStreamRef << ("WARNING: " + msg + '\n'); }

  inline void error(const std::string& msg, bool abort_run = false)
  {
    run_error_stream() << ("ERROR: " + msg + '\n');
    if (abort_run)
      RUN_ABORT(HandlerName + "::" + MethodName);
  }

  void dumpXml(xmlNodePtr cur, bool recursive = false);

  static void activateProgressOutput() { OutputEnabled = true; }

private:
  std::string HandlerName;
  std::string MethodName;
  std::vector<std::string> CallArgs;
  OutputChannel& DebugStreamRef;
  ScopeTracer(const ScopeTracer& a) : DebugStreamRef(debugChannel) {}

  static bool OutputEnabled;
};

template<class T>
inline ScopeTracer& operator<<(ScopeTracer& o, const T& val)
{
  run_debug() << val;
  return o;
}
}
#endif
