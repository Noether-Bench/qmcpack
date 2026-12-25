


#ifndef SIMLIB_KINKREPAIR_H
#define SIMLIB_KINKREPAIR_H

#include <cmath>
#include "ConfigDefs.h"

namespace simlib
{

struct KinkRepairParameters
{
  using ValueType = MCTraits::ValueType;
  using WorkFloatType  = MCTraits::WorkFloatType;

  WorkFloatType Rc;

  WorkFloatType C;

  WorkFloatType sg;

  FixedVector<ValueType, 5> alpha;

  KinkRepairParameters() : Rc(0.0), C(0.0), sg(1.0), alpha(0.0) {}
};


class KinkRepair
{
  using WorkFloatType = MCTraits::WorkFloatType;

public:
  KinkRepair(const KinkRepairParameters& param) : adjustParams(param) {}

  inline WorkFloatType logSecondDeriv(WorkFloatType r) const
  {
    auto& alpha = adjustParams.alpha;
    return 2.0 * alpha[2] + 6.0 * alpha[3] * r + 12.0 * alpha[4] * r * r;
  }

  inline WorkFloatType Rr(WorkFloatType r) const { return adjustParams.sg * std::exp(pr(r)); }

  inline WorkFloatType pr(WorkFloatType r) const
  {
    auto& alpha = adjustParams.alpha;
    return alpha[0] + alpha[1] * r + alpha[2] * r * r + alpha[3] * r * r * r + alpha[4] * r * r * r * r;
  }

  inline WorkFloatType dpr(WorkFloatType r) const
  {
    auto& alpha = adjustParams.alpha;
    return alpha[1] + 2.0 * alpha[2] * r + 3.0 * alpha[3] * r * r + 4.0 * alpha[4] * r * r * r;
  }

  KinkRepairParameters adjustParams;
};
}

#endif
