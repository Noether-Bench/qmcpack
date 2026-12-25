
#ifndef SIMLIB_ESTIMATOR_INPUT_H
#define SIMLIB_ESTIMATOR_INPUT_H

#include <string>
#include "ConfigDefs.h"
#include "Inputs/InputBlock.h"

#define LAMBDA_assignIfPresent \
  [&](auto& var, const std::string& tag) -> bool { return xml_section_.setIfPresent(var, tag); }

namespace simlib
{
namespace estimatorcheck
{

void rejectCenterAndCorner(InputBlock& config_section, const std::string& message_context);

}
}
#endif
