

#include "BlasThreadScope.h"
#include "config.h"

namespace simlib
{
BlasThreadScope::BlasThreadScope(int team_threads)
{
  prior_setting_ = 0;
}

BlasThreadScope::~BlasThreadScope()
{
}

bool BlasThreadScope::AllowsNestedThreads()
{
  return false;
}

}
