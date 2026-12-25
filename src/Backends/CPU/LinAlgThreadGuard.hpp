
#ifndef SIMLIB_LINALG_THREAD_GUARD_H
#define SIMLIB_LINALG_THREAD_GUARD_H

#include <memory>
#include <Threading/ThreadingHelpers.hpp>

namespace simlib
{
class LinAlgThreadGuard
{
  using ThreadLimitScope = Threading::ThreadCountGuard<ThreadRunner::OMP_THREADS>;
  std::unique_ptr<ThreadLimitScope> limit_guard_;

public:
  LinAlgThreadGuard();
  ~LinAlgThreadGuard();
};
}
#endif
