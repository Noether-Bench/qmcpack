

#ifndef SIMLIB_GPUDEVICEMANAGER_H
#define SIMLIB_GPUDEVICEMANAGER_H

namespace simlib
{

class GpuDeviceManager
{
  int default_device_idx;
  int gpu_device_count;

public:
  GpuDeviceManager(int& default_device_index, int& device_count, int rank_on_node, int ranks_on_node);

  void reportBuildOption() const;
};
}

#endif
