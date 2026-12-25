

#include "OffloadDeviceSet.h"
#include <stdexcept>
#include <string>
#include <omp.h>
#include "config.h"
#include "OutputRouter.h"
#include "PortableShared/assignDeviceForRank.h"

namespace simlib
{

OffloadDeviceSet::OffloadDeviceSet(int& default_device_index, int& device_count, int rank_on_node, int ranks_on_node)
    : offload_default_device_index(-1), offload_device_count(omp_get_num_devices())
{
  if (device_count == 0)
    device_count = offload_device_count;
  else if (device_count != offload_device_count)
  {
    std::string msg = "Inconsistent number of OmpSupport devices with the earlier entry! Previously " +
        std::to_string(device_count) + ", now " + std::to_string(offload_device_count) + ".";
    if (offload_device_count < device_count)
      msg += " Check that MC_GPU_ARCHS used to assemble this binary covers the GPUs of this node.";
    throw std::runtime_error(msg);
  }
  if (offload_device_count > ranks_on_node)
    run_warning() << "More OmpSupport devices than the number of MPI ranks. "
                  << "Some devices will be left idle.\n"
                  << "There is potential performance issue with the GPU affinity.\n";
  if (device_count > 0)
  {
    offload_default_device_index = assignDeviceForRank(offload_device_count, rank_on_node, ranks_on_node);
    if (default_device_index < 0)
      default_device_index = offload_default_device_index;
    else if (default_device_index != offload_default_device_index)
      throw std::runtime_error("Inconsistent assigned OmpSupport devices with the earlier entry!");
    omp_set_default_device(offload_default_device_index);
  }
}

void OffloadDeviceSet::reportBuildOption() const
{
  run_summary() << "  OmpSupport target offload to accelerators assemble option is enabled" << std::endl;
}

}
