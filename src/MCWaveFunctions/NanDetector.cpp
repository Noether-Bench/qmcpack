
#include <NanDetector.h>
#include "CPU/math.hpp"

namespace simlib
{

void NanDetector::screenParticleRatio(const WaveAmplitude& ratio, const std::string_view info)
{
  if (simlib::isnan(std::norm(ratio)))
  {
    std::ostringstream abort_message;
    abort_message << "NanDetector::screenParticleRatio error message: " << info << std::endl
                  << "  ratio = " << ratio << std::endl;
    throw std::runtime_error(abort_message.str());
  }
}

void NanDetector::screenParticleGradients(const SpatialDeriv& particle_gradient, const std::string_view info)
{
  if (simlib::isnan(std::norm(dot(particle_gradient, particle_gradient))))
  {
    std::ostringstream abort_message;
    abort_message << "NanDetector::screenParticleGradients error message: " << info << std::endl;
    for (int i = 0; i < particle_gradient.size(); ++i)
      if (simlib::isnan(std::norm(particle_gradient[i])))
        abort_message << "  particle_gradient[" << i << "] = " << particle_gradient[i] << std::endl;
    throw std::runtime_error(abort_message.str());
  }
}

}
