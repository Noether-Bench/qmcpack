
#ifndef SIMLIB_GRADCHECK_H
#define SIMLIB_GRADCHECK_H

#include "GradCheckInput.h"
#include "MCDrivers/WaveFnTuning/ParamObjective.h"
#include <fstream>



namespace simlib
{


class GradCheck
{
public:
  using Result_t = MCTraits::WorkFloatType;

  GradCheck(GradCheckInput&& input) : input_settings(std::move(input)), header_pending_(true), param_grad_col_(0) {}

  void run(ParamObjective& costEvaluator, const std::string& root_name);

private:
  GradCheckInput input_settings;

  std::ofstream param_grad_stream_;
  bool header_pending_;
  int param_grad_col_;
};

}

#endif
