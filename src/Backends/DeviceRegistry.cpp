

#include "DeviceRegistry.h"
#include <memory>
#include <stdexcept>
#include "CpuBackend/OutputRouter.h"

namespace simlib
{

DeviceRegistry::DeviceRegistry(int rank_on_node, int ranks_on_node)
    : default_device_index(-1),
      device_count(0),
      cuda_devices_(default_device_index, device_count, rank_on_node, ranks_on_node),
      offload_devices_(default_device_index, device_count, rank_on_node, ranks_on_node),
      unused_pad(0)
{
  if (device_count > 0)
  {
    if (ranks_on_node % device_count != 0)
      run_warning() << "The number of MPI ranks on the node is not divisible by the number of accelerators. "
                    << "Imbalanced load may cause performance loss.\n";
  }
}

DeviceRegistry::~DeviceRegistry() = default;

std::unique_ptr<DeviceRegistry> DeviceRegistry::global;

void DeviceRegistry::initSharedInstance(int rank_on_node, int ranks_on_node)
{
  if (global)
    throw std::runtime_error(
        "DeviceRegistry::initSharedInstance the global instance cannot be initialized again.");
  global = std::make_unique<DeviceRegistry>(rank_on_node, ranks_on_node);
}

const DeviceRegistry& DeviceRegistry::sharedInstance()
{
  if (!global)
    throw std::runtime_error("DeviceRegistry::sharedInstance the global instance was not initialized.");
  return *global;
}

void DeviceRegistry::reportBuildOption() const
{
  run_summary() << std::endl;
  cuda_devices_.reportBuildOption();
  offload_devices_.reportBuildOption();
}
}
