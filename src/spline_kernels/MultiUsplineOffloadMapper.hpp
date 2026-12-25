

#ifndef SIMLIB_MULTI_USPLINE_OFFLOAD_MAPPER_HPP
#define SIMLIB_MULTI_USPLINE_OFFLOAD_MAPPER_HPP

#include "MultiUsplineOffloadMapperBase.hpp"

namespace simlib
{
template<typename T>
class MultiUsplineOffloadMapper : public MultiUsplineOffloadMapperBase<T>
{
  using HostSplineSet = SplineBlockBase<T>;
  using MultiUsplineOffloadMapperBase<T>::host_splines_;
  using MultiUsplineOffloadMapperBase<T>::block_device_ptrs_;

  void uploadToDevice();

public:
  MultiUsplineOffloadMapper(const HostSplineSet& host_splines);

  ~MultiUsplineOffloadMapper() override;

  void pushToDevice() override;
};

extern template class MultiUsplineOffloadMapper<float>;
extern template class MultiUsplineOffloadMapper<double>;
}

#endif
