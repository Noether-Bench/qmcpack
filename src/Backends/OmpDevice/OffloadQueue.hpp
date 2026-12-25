
#ifndef SIMLIB_QUEUE_OFFLOAD_H
#define SIMLIB_QUEUE_OFFLOAD_H

#include "PortableShared/ExecStream.hpp"

namespace simlib
{

namespace accel_ops
{

template<>
class ExecStream<BackendKind::OPENMP_OFFLOAD> : public WorkQueueBase
{
public:
  template<class DSC>
  void stageToDevice(DSC& dataset, typename DSC::size_type size = 0, typename DSC::size_type offset = 0)
  {
    if (dataset.data() == dataset.offload_pointer())
      return;

    auto host_base = dataset.data();
    if (size == 0)
    {
      #pragma omp target update to(host_base[offset:dataset.size()])
    }
    else
    {
      #pragma omp target update to(host_base[offset:size])
    }
  }

  template<class DSC>
  void stageToHost(DSC& dataset, typename DSC::size_type size = 0, typename DSC::size_type offset = 0)
  {
    if (dataset.data() == dataset.offload_pointer())
      return;

    auto host_base = dataset.data();
    if (size == 0)
    {
      #pragma omp target update from(host_base[offset:dataset.size()])
    }
    else
    {
      #pragma omp target update from(host_base[offset:size])
    }
  }

  void sync() {}
};

}

}

#endif
