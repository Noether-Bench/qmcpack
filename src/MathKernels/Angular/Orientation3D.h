

#ifndef SIMLIB_ORIENTATION_3D_H
#define SIMLIB_ORIENTATION_3D_H

#include "Collections/CoreContainers/FullTensor.h"
#include "config/stdlib/MathDefs.h"

namespace simlib
{


template<typename T>
inline FullTensor<T, 3> orientationFromUniforms(T phi_draw, T psi_draw, T third_draw)
{
  T phi(TWO_PI_RAD * phi_draw);
  T psi(TWO_PI_RAD * psi_draw);
  T cth(1.0 - 2 * third_draw);
  T sph(std::sin(phi)), cph(std::cos(phi));
  T sth(std::sqrt(1.0 - cth * cth));
  T sps(std::sin(psi)), cps(std::cos(psi));
  return FullTensor<T,3>( cph * cth * cps - sph * sps,
                      sph * cth * cps + cph * sps,
                     -sth * cps,
                     -cph * cth * sps - sph * cps,
                     -sph * cth * sps + cph * cps,
                      sth * sps,
                      cph * sth,
                      sph * sth,
                      cth);
}

}
#endif
