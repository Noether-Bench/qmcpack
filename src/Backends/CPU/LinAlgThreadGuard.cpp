
#include "LinAlgThreadGuard.hpp"

namespace simlib
{
  LinAlgThreadGuard::LinAlgThreadGuard()
  {
    limit_guard_ = std::make_unique<ThreadLimitScope>();
  }

  LinAlgThreadGuard::~LinAlgThreadGuard() = default;
}
