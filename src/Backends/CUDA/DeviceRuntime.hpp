

#ifndef SIMLIB_GPU_RUNTIME_H
#define SIMLIB_GPU_RUNTIME_H

#include <cstddef>
#include <string>
#include "config.h"
#include <cuda_runtime.h>

#define gpuErrorCheck(ans, cause)                \
  {                                               \
    gpuAssert((ans), cause, __FILE__, __LINE__); \
  }

#define gpuCheck(ans)                         \
  {                                            \
    gpuAssert((ans), "", __FILE__, __LINE__); \
  }

void gpuAssert(cudaError_t code, const std::string& cause, const char* filename, int line, bool abort = true);

#endif
