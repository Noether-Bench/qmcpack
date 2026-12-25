

#include "AccelMemoryGpu.hpp"

namespace simlib
{
namespace accel_ops
{
UsageLedger AccelMemory<BackendKind::CUDA>::dev_mem_ledger_;

template class AccelMemory<BackendKind::CUDA>;
}
}
