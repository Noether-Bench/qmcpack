

#ifndef SIMLIB_NANDETECTOR_H
#define SIMLIB_NANDETECTOR_H

#include "ConfigDefs.h"

namespace simlib
{

namespace NanDetector
{
using WaveAmplitude = MCTraits::FullTypes::ValueType;
using SpatialDeriv  = MCTraits::SpatialDeriv;

void screenParticleRatio(const WaveAmplitude& ratio, const std::string_view info);

void screenParticleGradients(const SpatialDeriv& particle_gradient, const std::string_view info);
} // namespace NanDetector
}
#endif
