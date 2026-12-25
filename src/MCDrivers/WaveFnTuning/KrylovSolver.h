
#ifndef SIMLIB_KRYLOVSOLVER_H
#define SIMLIB_KRYLOVSOLVER_H


#include <ConfigDefs.h>
#include <WallTimer.h>

namespace simlib
{
class ParamObjective;

class KrylovSolver
{
  using WorkFloat = MCTraits::WorkFloatType;

public:
  KrylovSolver(WorkFloat thr = 1e-6, WorkFloat diagShift = 0);

  int run(ParamObjective& objectiveFn, const std::vector<WorkFloat>& rhsVector, std::vector<WorkFloat>& paramUpdate);

  WorkFloat queryNonlinearScale(const ParamObjective& objectiveFn) const;

private:
  WorkFloat tolerance_;
  WorkFloat diag_shift_;
  std::vector<WorkFloat> matvec_;
  std::vector<WorkFloat> cg_solution_;
  WallTimer& krylov_timer_;

  void queryNonlinearBounds(int& first, int& last, const ParamObjective& objectiveFn) const;
};

}
#endif
