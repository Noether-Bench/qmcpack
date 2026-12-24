
#ifndef SIMLIB_QUEUE_GPU_H
#define SIMLIB_QUEUE_GPU_H

#include "PortableShared/ExecStream.hpp"
#include "DeviceRuntime.hpp"

namespace simlib
{

namespace accel_ops
{

template<>
class ExecStream<BackendKind::CUDA> : public WorkQueueBase
{
public:
  ExecStream() { gpuErrorCheck(cudaStreamCreate(&native_stream_), "cudaStreamCreate failed!"); }

  ~ExecStream() { gpuErrorCheck(cudaStreamDestroy(native_stream_), "cudaStreamDestroy failed!"); }

  cudaStream_t getBackendStream() { return native_stream_; }

  template<class T>
  inline ExecStream& memcpy(T* dst, const T* src, size_t size)
  {
    gpuErrorCheck(cudaMemcpyAsync(dst, src, sizeof(T) * size, cudaMemcpyDefault, native_stream_),
                   "cudaMemcpyAsync failed!");
    return *this;
  }

  template<class DSC>
  void stageToDevice(DSC& dataset, typename DSC::size_type size = 0, typename DSC::size_type offset = 0)
  {
    if (dataset.data() == dataset.offload_pointer())
      return;

    memcpy(dataset.offload_pointer() + offset, dataset.data() + offset, size ? size : dataset.size());
  }

  template<class DSC>
  void stageToHost(DSC& dataset, typename DSC::size_type size = 0, typename DSC::size_type offset = 0)
  {
    if (dataset.data() == dataset.offload_pointer())
      return;

    memcpy(dataset.data() + offset, dataset.offload_pointer() + offset, size ? size : dataset.size());
  }

  void sync() { gpuErrorCheck(cudaStreamSynchronize(native_stream_), "cudaStreamSynchronize failed!"); }

private:
  cudaStream_t native_stream_;
};

}

}

#endif
