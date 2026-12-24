
#ifndef SIMLIB_QUEUE_H
#define SIMLIB_QUEUE_H

#include "BackendKinds.hpp"

namespace simlib
{

namespace accel_ops
{

template<BackendKind PL>
class ExecStream;

class WorkQueueBase
{
public:
  virtual ~WorkQueueBase() = default;
};

}

}

#endif
