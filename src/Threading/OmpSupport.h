

#ifndef CORE_OMP_SUPPORT_H
#define CORE_OMP_SUPPORT_H

#include "config.h"

#include <omp.h>

inline int nextLevelThreadCount()
{
  int team_threads = 1;
#pragma omp parallel
  {
#pragma omp masked
    team_threads = omp_get_num_threads();
  }
  return team_threads;
}

#endif
