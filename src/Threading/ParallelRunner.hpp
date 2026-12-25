
#ifndef SIMLIB_PARALLELRUNNER_HPP
#define SIMLIB_PARALLELRUNNER_HPP

#include "Threading/ThreadQuery.hpp"
#include <atomic>
#include <stdexcept>
#include <string>
#include <exception>
#include <iostream>
#include "Threading/OmpSupport.h"

namespace simlib
{
template<ThreadRunner TT = ThreadRunner::OMP_THREADS>
class ParallelRunner
{
public:
  template<typename F, typename... Args>
  void operator()(int task_count, F&& f, Args&&... args);
};

}

namespace simlib
{
template<>
template<typename F, typename... Args>
void ParallelRunner<ThreadRunner::OMP_THREADS>::operator()(int task_count, F&& f, Args&&... args)
{
  const std::string nested_run_msg{"ParallelRunner should not be used for nested openmp threading\n"};
  if (omp_get_level() > 0)
    throw std::runtime_error(nested_run_msg);
  std::exception_ptr first_failure;
  std::atomic<bool> failure_flag{false};

  auto log_failure = [&](const std::string& msg) {
#pragma omp critical
    if (!first_failure)
    {
      first_failure = std::make_exception_ptr(std::runtime_error(msg));
      failure_flag.store(true, std::memory_order_release);
    }
    else
    {
      std::cerr << msg;
      if (msg.empty() || msg.back() != '\n')
        std::cerr << '\n';
    }
  };

#pragma omp parallel for
  for (int task_index = 0; task_index < task_count; ++task_index)
  {
    if (failure_flag.load(std::memory_order_acquire))
      continue;
    const std::string failure_context = "Unexpected exception thrown in threaded section: task_index " + std::to_string(task_index);
    try
    {
      f(task_index, std::forward<Args>(args)...);
    }
    catch (const std::exception& e)
    {
      log_failure(failure_context + " " + e.what());
    }
    catch (...)
    {
      log_failure(failure_context + " unknown exception type not derived from std::exception");
    }
  }
  if (failure_flag.load(std::memory_order_acquire))
    std::rethrow_exception(first_failure);
}

}
#endif
