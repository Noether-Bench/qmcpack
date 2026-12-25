

#include "MultiUsplineOffloadMapper.hpp"
#include "OmpDevice/OffloadUsage.hpp"

namespace simlib
{
extern UsageLedger offload_mem_usage;

template<typename T>
MultiUsplineOffloadMapper<T>::MultiUsplineOffloadMapper(const HostSplineSet& host_splines)
    : MultiUsplineOffloadMapperBase<T>(host_splines)
{ uploadToDevice(); }

template<typename T>
void MultiUsplineOffloadMapper<T>::uploadToDevice()
{
  block_device_ptrs_.resize(host_splines_.splineBlockTotal(), nullptr);
  for (int ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
  {
    auto* spline_m = &host_splines_.blockAt(ib);
    if (spline_m->coef_count > 0)
    {
      auto* param_vec = spline_m->param_vec;
      #pragma omp target enter data map(to: spline_m[:1]) map(alloc: param_vec[:spline_m->coef_count])
      offload_mem_usage.recordAllocation(sizeof(decltype(*spline_m)) + spline_m->coef_count * sizeof(T));
      T* device_address = nullptr;
      #pragma omp target data use_device_ptr(param_vec)
      { device_address = param_vec; }
      block_device_ptrs_[ib] = device_address;
    }
  }
}

template<typename T>
void MultiUsplineOffloadMapper<T>::pushToDevice()
{
  for (int ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
  {
    auto* spline_m = &host_splines_.blockAt(ib);
    if (spline_m->coef_count > 0)
    {
      auto* param_vec = spline_m->param_vec;
      #pragma omp target update to(param_vec[:spline_m->coef_count])
    }
  }
}

template<typename T>
MultiUsplineOffloadMapper<T>::~MultiUsplineOffloadMapper()
{
  for (int ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
  {
    auto* spline_m = &host_splines_.blockAt(ib);
    if (spline_m->coef_count > 0)
    {
      auto* param_vec = spline_m->param_vec;
      #pragma omp target exit data map(delete: spline_m[:1]) map(delete: param_vec[:spline_m->coef_count])
      offload_mem_usage.recordRelease(sizeof(decltype(*spline_m)) + spline_m->coef_count * sizeof(T));
    }
  }
}

template class MultiUsplineOffloadMapper<float>;
template class MultiUsplineOffloadMapper<double>;
}
