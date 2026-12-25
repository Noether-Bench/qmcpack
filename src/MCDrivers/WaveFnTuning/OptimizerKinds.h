
#ifndef SIMLIB_OPTIMIZER_KIND_HEADER
#define SIMLIB_OPTIMIZER_KIND_HEADER
namespace simlib
{
enum class OptimizerKind
{
  NO_OPTIMIZER,
  POLY_FIT,
  STEP_SCALING,
  LINE_SEARCH,
  SINGLE_SHIFT,
  GRADIENT_STEP,
  GRADIENT_CHECK,
  NATURAL_GRADIENT_CG
};

const std::map<std::string, OptimizerKind> OptimizerKindFromLabel =
    {{"quartic", OptimizerKind::POLY_FIT}, {"scale_multiplier", OptimizerKind::STEP_SCALING}, {"linemin", OptimizerKind::LINE_SEARCH},
  {"EnergyShiftOnly", OptimizerKind::SINGLE_SHIFT}, {"descent", OptimizerKind::GRADIENT_STEP},
     {"gradient_test", OptimizerKind::GRADIENT_CHECK},
     {"sr_cg", OptimizerKind::NATURAL_GRADIENT_CG}};

}
#endif
