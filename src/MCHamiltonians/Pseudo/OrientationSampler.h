

#ifndef SIMLIB_ORIENTATION_SAMPLER_H
#define SIMLIB_ORIENTATION_SAMPLER_H

#include "ConfigDefs.h"
#include "MiscTools/DefaultRng.h"
#include "MathKernels/Angular/Orientation3D.h"
#include <array>

namespace simlib
{

inline MCTraits::SpatialTensor drawOrientationTensor(RngInterface<MCTraits::FullReal>& rng)
{
  auto phi_draw = rng();
  auto psi_draw = rng();
  auto third_draw = rng();
  return orientationFromUniforms<MCTraits::WorkFloatType>(phi_draw, psi_draw, third_draw);
}

}
#endif
