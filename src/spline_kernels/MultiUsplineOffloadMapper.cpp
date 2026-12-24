

#include "MultiUsplineOffloadMapper.hpp"
#include <omp.h>
#include <vector>
#include "OmpDevice/OffloadUsage.hpp"

namespace simlib
{
extern UsageLedger offload_mem_usage;

namespace
{
template<typename T, typename TABLE>
void sendTable(const TABLE& table, T* device_table)
{
  const size_t plane = table.x_pitch, row = table.y_coef_stride, knot = table.z_step;
  const size_t num_z = row / knot;
  std::vector<T> staged(plane);
  for (size_t start = 0; start < table.coef_count; start += plane)
  {
    for (size_t iy = 0; iy < plane; iy += row)
      for (size_t iz = 0; iz < num_z; iz++)
        for (size_t is = 0; is < knot; is++)
          staged[iy + is * num_z + iz] = table.param_vec[start + iy + iz * knot + is];
    omp_target_memcpy(device_table, staged.data(), plane * sizeof(T), start * sizeof(T), 0, omp_get_default_device(),
                      omp_get_initial_device());
  }
}
} // namespace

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
      #pragma omp target enter data map(to: spline_m[:1])
      block_device_ptrs_[ib] =
          static_cast<T*>(omp_target_alloc(spline_m->coef_count * sizeof(T), omp_get_default_device()));
      offload_mem_usage.recordAllocation(sizeof(decltype(*spline_m)) + spline_m->coef_count * sizeof(T));
    }
  }
}

template<typename T>
void MultiUsplineOffloadMapper<T>::pushToDevice()
{
  for (int ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
    if (block_device_ptrs_[ib])
      sendTable(host_splines_.blockAt(ib), const_cast<T*>(block_device_ptrs_[ib]));
}

template<typename T>
MultiUsplineOffloadMapper<T>::~MultiUsplineOffloadMapper()
{
  for (int ib = 0; ib < host_splines_.splineBlockTotal(); ib++)
  {
    auto* spline_m = &host_splines_.blockAt(ib);
    if (spline_m->coef_count > 0)
    {
      omp_target_free(const_cast<T*>(block_device_ptrs_[ib]), omp_get_default_device());
      #pragma omp target exit data map(delete: spline_m[:1])
      offload_mem_usage.recordRelease(sizeof(decltype(*spline_m)) + spline_m->coef_count * sizeof(T));
    }
  }
}

template class MultiUsplineOffloadMapper<float>;
template class MultiUsplineOffloadMapper<double>;
}
