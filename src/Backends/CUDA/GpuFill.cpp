

#include "GpuFill.hpp"
#include <stdexcept>
#include "DeviceRuntime.hpp"

namespace simlib
{
template<typename T>
void gpu_fill_n(T* ptr, size_t n, const T& value)
{
  if (value != T())
    throw std::runtime_error("gpu_fill_n doesn't support fill non T() values!");
  gpuErrorCheck(cudaMemset(ptr, 0, n * sizeof(T)), "Memset failed in gpu_fill_n!");
}

template void gpu_fill_n<int>(int* ptr, size_t n, const int& value);
template void gpu_fill_n<size_t>(size_t* ptr, size_t n, const size_t& value);

template void gpu_fill_n<float>(float* ptr, size_t n, const float& value);
template void gpu_fill_n<double>(double* ptr, size_t n, const double& value);

template void gpu_fill_n<std::complex<float>>(std::complex<float>* ptr, size_t n, const std::complex<float>& value);
template void gpu_fill_n<std::complex<double>>(std::complex<double>* ptr, size_t n, const std::complex<double>& value);
}
