
#ifndef SIMLIB_COMPUTE_CONFIG_H__
#define SIMLIB_COMPUTE_CONFIG_H__

#include "config.h"

namespace simlib
{

struct ComputeConfig
{
  bool complex_valued;
  bool mixed_prec_enabled;

  ComputeConfig()
      : complex_valued(
#ifdef MC_COMPLEX
            true
#else
            false
#endif
            ),
        mixed_prec_enabled(
            false
        )
  {}
};

}

#endif
