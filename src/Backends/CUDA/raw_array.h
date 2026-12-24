
#ifndef SIMLIB_RAW_ARRAY_CUH
#define SIMLIB_RAW_ARRAY_CUH

#include <cstddef>

namespace simlib
{
namespace device
{
template<class T, std::size_t N>
struct raw_array
{
  using value_type                  = T;
  static constexpr std::size_t size = N;
  alignas(T) unsigned char storage_[N * sizeof(T)];

  __device__ T* data() { return reinterpret_cast<T*>(storage_); }

  __device__ const T* data() const { return reinterpret_cast<const T*>(storage_); }

  __device__ T& operator[](unsigned int idx) { return data()[idx]; }

  __device__ T const& operator[](unsigned int idx) const { return data()[idx]; }
};
}
}
#endif
