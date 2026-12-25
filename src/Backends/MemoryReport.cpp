

#include "MemoryReport.h"
#include <cstring>
#include <string>
#include <iomanip>
#include "CpuBackend/hostinfo.h"
#include "OmpDevice/OffloadUsage.hpp"
#include "AllocatorAliases.hpp"

namespace simlib
{
void write_memory_report(const std::string& section_caption, std::ostream& log)
{
  std::string divider_line;
  for (std::string::size_type i = 0; i < section_caption.size() + 30; i++)
    divider_line += "=";
  log << divider_line << std::endl;
  log << "--- Memory usage summary : " << section_caption << " ---" << std::endl;
  log << divider_line << std::endl;
  log << std::right;
  log << "Available memory on node 0, free + buffers : " << std::setw(7) << (availablememory() >> 20) << " MiB" << std::endl;
  log << "Memory footprint by rank 0 on node 0       : " << std::setw(7) << (peakresidentkb() >> 10) << " MiB" << std::endl;
  log << "Device memory allocated via OmpSupport offload : " << std::setw(7) << (offload_mem_usage.bytesInUse() >> 20)
      << " MiB" << std::endl;
  log << "Device memory allocated via CUDA allocator : " << std::setw(7)
      << (accel_ops::AccelMemory<BackendKind::CUDA>::deviceBytesInUse() >> 20) << " MiB" << std::endl;
  log << "Free memory on the default device          : " << std::setw(7)
      << (accel_ops::AccelMemory<BackendKind::CUDA>::queryDeviceFree() >> 20) << " MiB" << std::endl;
  log << divider_line << std::endl;
}

}
