
#ifndef SIMLIB_BLAS_THREAD_SCOPE_H
#define SIMLIB_BLAS_THREAD_SCOPE_H

namespace simlib
{
class BlasThreadScope
{
  int prior_setting_;

public:
  BlasThreadScope(int team_threads);
  ~BlasThreadScope();

  static bool AllowsNestedThreads();
};
}
#endif
