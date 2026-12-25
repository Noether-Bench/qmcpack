

#include "DeviceRuntime.hpp"
#include <iostream>
#include <sstream>
#include <stdexcept>

void gpuAssert(cudaError_t code, const std::string& cause, const char* filename, int line, bool abort)
{
  if (code != cudaSuccess)
  {
    std::ostringstream err;
    err << "gpuAssert: " << cudaGetErrorName(code) << " " << cudaGetErrorString(code) << ", file " << filename
        << ", line " << line << std::endl
        << cause << std::endl;
    std::cerr << err.str();
    if (abort)
      throw std::runtime_error(cause);
  }
}
