#ifndef SIMLIB_PROFILE_SCOPE_GUARD_H
#define SIMLIB_PROFILE_SCOPE_GUARD_H

#include "config.h"
#include "CUDA/DeviceRuntime.hpp"
#include <cuda_profiler_api.h>

namespace simlib
{

class ProfileScopeGuard
{
public:
  ProfileScopeGuard(bool active) : enabled_(active)
  {
    if (enabled_)
    {
      gpuErrorCheck(cudaProfilerStart(), "cudaProfilerStart failed!");
    }
  }

  ~ProfileScopeGuard()
  {
    if (enabled_)
    {
      gpuErrorCheck(cudaProfilerStop(), "cudaProfilerStop failed!");
    }
  }

  bool isEnabled() const { return enabled_; }

private:
  const bool enabled_;
};
}
#endif
