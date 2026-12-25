

#ifndef SIMLIB_OFFLOAD_DEVICE_SET_H
#define SIMLIB_OFFLOAD_DEVICE_SET_H

namespace simlib
{

class OffloadDeviceSet
{
  int offload_default_device_index;
  const int offload_device_count;

public:
  OffloadDeviceSet(int& default_device_index, int& device_count, int rank_on_node, int ranks_on_node);

  void reportBuildOption() const;
};
}

#endif
