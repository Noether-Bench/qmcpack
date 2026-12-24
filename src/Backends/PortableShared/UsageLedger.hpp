

#ifndef SIMLIB_USAGE_LEDGER_H
#define SIMLIB_USAGE_LEDGER_H

#include <cstddef>
#include <atomic>

namespace simlib
{

class UsageLedger
{
  std::atomic<size_t> bytes_in_use{0};

public:
  void recordAllocation(size_t n) { bytes_in_use += n; }
  void recordRelease(size_t n) { bytes_in_use -= n; }
  size_t bytesInUse() const { return bytes_in_use; }
};
}
#endif
