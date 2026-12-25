

#ifndef SIMLIB_LINEARSTEPSOLVER_H
#define SIMLIB_LINEARSTEPSOLVER_H

#include <ConfigDefs.h>
#include <WallTimer.h>
#include <CoreContainers/CoreMatrix.h>

namespace simlib
{
class ParamObjective;

class LinearStepSolver
{
  using WorkFloat = MCTraits::WorkFloatType;

  static void queryNonlinearBounds(int& first, int& last, const ParamObjective& objectiveFn);

public:
  static WorkFloat selectSpectrumValue(std::vector<WorkFloat>& spectrum_values,
                               Table2D<WorkFloat>& spectrum_vectors,
                               WorkFloat ref_diag,
                               std::vector<WorkFloat>& ev);

  static WorkFloat getLowestSpectrumMode_Inv(Table2D<WorkFloat>& A, Table2D<WorkFloat>& B, std::vector<WorkFloat>& ev);

  static WorkFloat getLowestSpectrumMode_Gen(Table2D<WorkFloat>& A, Table2D<WorkFloat>& B, std::vector<WorkFloat>& ev);

  static WorkFloat getLowestSpectrumMode(Table2D<WorkFloat>& A, std::vector<WorkFloat>& ev);
  static WorkFloat queryNonlinearScale(std::vector<WorkFloat>& dP, Table2D<WorkFloat>& S, const ParamObjective& objectiveFn);
};
}
#endif
