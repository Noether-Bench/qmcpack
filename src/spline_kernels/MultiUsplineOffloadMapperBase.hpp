

#ifndef SIMLIB_MULTI_USPLINE_OFFLOAD_MAPPER_BASE_HPP
#define SIMLIB_MULTI_USPLINE_OFFLOAD_MAPPER_BASE_HPP

#include "SplineBlockBase.hpp"
#include <vector>

namespace simlib
{
template<typename T>
class MultiUsplineOffloadMapperBase
{
protected:
  using HostSplineSet = SplineBlockBase<T>;

  const HostSplineSet& host_splines_;
  std::vector<const T*> block_device_ptrs_;

public:
  MultiUsplineOffloadMapperBase(const HostSplineSet& host_splines);
  virtual ~MultiUsplineOffloadMapperBase() = default;

  virtual void pushToDevice() = 0;


  void batch_evaluate_v(int position_count, float* position_batch, int pos_record_stride, float* spline_v, size_t batch_entry_stride);
  void batch_evaluate_v(int position_count, double* position_batch, int pos_record_stride, double* spline_v, size_t batch_entry_stride);

  void batch_evaluate_vdh(int position_count,
                       float* position_batch,
                       int pos_record_stride,
                       float* spline_vgh,
                       size_t batch_entry_stride,
                       size_t field_pitch);

  void batch_evaluate_vdh(int position_count,
                       double* position_batch,
                       int pos_record_stride,
                       double* spline_vgh,
                       size_t batch_entry_stride,
                       size_t field_pitch);

private:
  template<typename VT>
  void batch_evaluate_v_impl(int position_count, VT* position_batch, int pos_record_stride, VT* spline_v, size_t batch_entry_stride);

  template<typename VT>
  void batch_evaluate_vdh_impl(int position_count,
                            VT* position_batch,
                            int pos_record_stride,
                            VT* spline_vgh,
                            size_t batch_entry_stride,
                            size_t field_pitch);
};


extern template class MultiUsplineOffloadMapperBase<float>;
extern template class MultiUsplineOffloadMapperBase<double>;
}

#endif
