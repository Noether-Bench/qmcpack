

#include <cstddef>
#include <atomic>

namespace simlib
{
  std::atomic<size_t> hybrid_bytes_allocated(0);
}
