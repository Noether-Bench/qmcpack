
#ifndef SIMLIB_THREAD_COUNT_HPP
#define SIMLIB_THREAD_COUNT_HPP

#include "Threading/ThreadQuery.hpp"
#include "Threading/OmpSupport.h"

namespace simlib
{
namespace Threading
{
template<ThreadRunner TT = ThreadRunner::OMP_THREADS>
class ThreadCountGuard
{
  ThreadCountGuard() {}
};

template<>
class ThreadCountGuard<ThreadRunner::OMP_THREADS>
{
private:
  const int saved_thread_limit_;

public:
  ThreadCountGuard() : saved_thread_limit_(omp_get_max_threads()) {}

  ~ThreadCountGuard() { omp_set_num_threads(saved_thread_limit_); }
};

template<ThreadRunner TT = ThreadRunner::OMP_THREADS>
class ThreadCountOverride : private ThreadCountGuard<TT>
{
  ThreadCountOverride(int thread_limit) {}
};

template<>
class ThreadCountOverride<ThreadRunner::OMP_THREADS> : private ThreadCountGuard<ThreadRunner::OMP_THREADS>
{
public:
  ThreadCountOverride(int thread_limit) { omp_set_num_threads(thread_limit); }
};

}
}

#endif
