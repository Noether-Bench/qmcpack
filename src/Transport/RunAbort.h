
#ifndef SIMLIB_RUNABORT_H
#define SIMLIB_RUNABORT_H

#include <string>
#include <sstream>

void breakableRunAbort(const std::string& message_text);

#define RUN_ABORT(msg)                                   \
  {                                                      \
    std::ostringstream abort_message;                    \
    abort_message << "Fatal Error. Aborting at " << msg; \
    breakableRunAbort(abort_message.str());              \
  }

#define RUN_ABORT_TRACE(f, l, msg)                                                  \
  {                                                                                 \
    std::ostringstream abort_message;                                               \
    abort_message << "Fatal Error. Aborting at " << l << "::" << f << "\n " << msg; \
    breakableRunAbort(abort_message.str());                                         \
  }

#endif
