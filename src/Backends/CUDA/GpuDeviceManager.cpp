

#include "GpuDeviceManager.h"
#include <stdexcept>
#include <string>
#include "OutputRouter.h"
#include "DeviceRuntime.hpp"
#include "PortableShared/assignDeviceForRank.h"

namespace simlib
{
GpuDeviceManager::GpuDeviceManager(int& default_device_index, int& device_count, int rank_on_node, int ranks_on_node)
    : default_device_idx(-1), gpu_device_count(0)
{
  gpuErrorCheck(cudaGetDeviceCount(&gpu_device_count), "cudaGetDeviceCount failed!");
  if (device_count == 0)
    device_count = gpu_device_count;
  else if (device_count != gpu_device_count)
    throw std::runtime_error("Inconsistent number of CUDA devices with the earlier entry! Previously " +
                             std::to_string(device_count) + ", now " + std::to_string(gpu_device_count) + ".");
  if (gpu_device_count > ranks_on_node)
    run_warning() << "More CUDA devices than the number of MPI ranks. "
                  << "Some devices will be left idle.\n"
                  << "There is potential performance issue with the GPU affinity. "
                  << "Use CUDA_VISIBLE_DEVICE or MPI launcher to expose desired devices.\n";
  if (device_count > 0)
  {
    default_device_idx = assignDeviceForRank(gpu_device_count, rank_on_node, ranks_on_node);
    if (default_device_index < 0)
      default_device_index = default_device_idx;
    else if (default_device_index != default_device_idx)
      throw std::runtime_error("Inconsistent assigned CUDA devices with the earlier entry!");

#pragma omp parallel
    {
      gpuErrorCheck(cudaSetDevice(default_device_idx), "cudaSetDevice failed!");
      gpuErrorCheck(cudaFree(0), "cudaFree failed!");
    }
  }
}

void GpuDeviceManager::reportBuildOption() const
{
  run_summary() << "  CUDA acceleration assemble option is enabled" << std::endl;
}

}
