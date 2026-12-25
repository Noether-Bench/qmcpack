

#ifndef CORE_LRBREAKUP_PARAMETERS_H
#define CORE_LRBREAKUP_PARAMETERS_H

#include <iostream>
#include "config.h"
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"

namespace simlib
{
template<typename T, unsigned D>
class LongRangeSplitParams;

template<typename T>
class LongRangeSplitParams<T, 3>
{
public:
  T product_cutoff;
  T real_radius;
  T LR_recip_cutoff;
  T LR_accuracy;
  unsigned ndim;
  unsigned grid_point_count;

  LongRangeSplitParams()
      : product_cutoff(15.0), real_radius(1e6), LR_recip_cutoff(0.0), LR_accuracy(3e-4), ndim(3), grid_point_count(1001)
  {}

  void computeSplitCutoffs(const FixedVector<FixedVector<T, 3>, 3>& a)
  {
    FixedVector<T, 3> b, c, d, x;
    c     = 0.5 * (a[0] + a[1] + a[2]);
    real_radius = 1.e+6;
    FullTensor<int, 3> cyclic_pairs(0, 1, 2, 1, 2, 0, 2, 0, 1);
    for (int i = 0; i < 3; i++)
    {
      FixedVector<T, 3> v1 = a[cyclic_pairs(i, 1)];
      FixedVector<T, 3> v2 = a[cyclic_pairs(i, 2)];
      T proj_coeff1             = (dot(v2, v2) * dot(c, v1) - dot(v1, v2) * dot(c, v2)) /
          (dot(v1, v1) * dot(v2, v2) - dot(v1, v2) * dot(v1, v2));
      T proj_coeff2 = (dot(v1, v1) * dot(c, v2) - dot(v1, v2) * dot(c, v1)) /
          (dot(v1, v1) * dot(v2, v2) - dot(v1, v2) * dot(v1, v2));
      FixedVector<T, 3> p = proj_coeff1 * v1 + proj_coeff2 * v2;
      T pair_separation             = sqrt(dot(p - c, p - c));
      real_radius              = std::min(real_radius, pair_separation);
    }
    LR_recip_cutoff = product_cutoff / real_radius;
  }

  void printSplitCutoffs(std::ostream& out)
  {
    out << "  Long-range breakup value_tags:" << std::endl;
    out << "    rc*kc = " << product_cutoff << "; rc = " << real_radius << "; kc = " << LR_recip_cutoff << "; tol = " << LR_accuracy
        << std::endl;
  }
};
}
#endif
