

#ifndef SIMLIB_THREAD_QUERY_HPP
#define SIMLIB_THREAD_QUERY_HPP

#include "OmpSupport.h"


namespace simlib
{
enum class ThreadRunner
{
  OMP_THREADS,
};

namespace Threading
{
using simlib::ThreadRunner;

template<ThreadRunner TT = ThreadRunner::OMP_THREADS>
unsigned int maxThreadCount();

template<>
inline unsigned int maxThreadCount<ThreadRunner::OMP_THREADS>()
{
  return omp_get_max_threads();
}

template<ThreadRunner TT = ThreadRunner::OMP_THREADS>
unsigned int currentThreadId();

template<>
inline unsigned int currentThreadId<ThreadRunner::OMP_THREADS>()
{
  return omp_get_thread_num();
}


}
}
#endif
