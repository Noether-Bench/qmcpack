

#ifndef SIMLIB_DEVICE_REGISTRY_H
#define SIMLIB_DEVICE_REGISTRY_H

#include <memory>
#include <config.h>
#include "CUDA/GpuDeviceManager.h"
#include "OmpDevice/OffloadDeviceSet.h"

namespace simlib
{

class DeviceRegistry
{
public:
  DeviceRegistry(int rank_on_node, int ranks_on_node);

  ~DeviceRegistry();

  int getDefaultDeviceIndex() const { return default_device_index; }
  int getDeviceCount() const { return device_count; }

  const auto& getCudaDevices() const { return cuda_devices_; }
  const auto& getOffloadDevices() const { return offload_devices_; }

  static void initSharedInstance(int rank_on_node, int ranks_on_node);
  static const DeviceRegistry& sharedInstance();

  void reportBuildOption() const;

private:
  static std::unique_ptr<DeviceRegistry> global;
  int default_device_index;
  int device_count;
  GpuDeviceManager cuda_devices_;
  OffloadDeviceSet offload_devices_;
  int unused_pad;
};

}

#endif
