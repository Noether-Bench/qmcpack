

#ifndef SIMLIB_GPUFILL_H
#define SIMLIB_GPUFILL_H

#include <complex>
#include <stdexcept>
#include <cstddef>

namespace simlib
{
template<typename T>
void gpu_fill_n(T* ptr, size_t n, const T& value);

extern template void gpu_fill_n<int>(int* ptr, size_t n, const int& value);
extern template void gpu_fill_n<size_t>(size_t* ptr, size_t n, const size_t& value);

extern template void gpu_fill_n<float>(float* ptr, size_t n, const float& value);
extern template void gpu_fill_n<double>(double* ptr, size_t n, const double& value);

extern template void gpu_fill_n<std::complex<float>>(std::complex<float>* ptr,
                                                     size_t n,
                                                     const std::complex<float>& value);
extern template void gpu_fill_n<std::complex<double>>(std::complex<double>* ptr,
                                                      size_t n,
                                                      const std::complex<double>& value);

}
#endif
