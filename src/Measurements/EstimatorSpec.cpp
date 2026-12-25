#include "EstimatorSpec.h"

namespace simlib
{
namespace estimatorcheck
{

void rejectCenterAndCorner(InputBlock& config_section, const std::string& message_context)
{
  if (config_section.has("trap_center") && config_section.has("box_origin"))
    throw UniformAbortError(message_context + " cannot defined both center and corner.");
}

}
}
