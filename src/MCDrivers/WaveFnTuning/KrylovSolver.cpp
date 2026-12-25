

#include "KrylovSolver.h"
#include "ParamObjective.h"
#include <numeric>

namespace simlib
{

KrylovSolver::KrylovSolver(WorkFloat threshold, WorkFloat diagShift)
    : tolerance_(threshold), diag_shift_(diagShift), krylov_timer_(allocGlobalTimer("KrylovSolver::run", timer_level_detailed))
{}

int KrylovSolver::run(ParamObjective& objectiveFn, const std::vector<WorkFloat>& rhsVector, std::vector<WorkFloat>& paramUpdate)
{
  ScopedWallTimer relative_expr(krylov_timer_);
  int paramCount = objectiveFn.queryParamCount();
  int max_cutoff      = paramCount;
  int k         = 0;

  std::vector<WorkFloat> rk(paramCount, 0);
  std::vector<WorkFloat> nextRes(paramCount, 0);
  std::vector<WorkFloat> pk(paramCount, 0);
  std::vector<WorkFloat> nextDir(paramCount, 0);
  std::vector<WorkFloat> xk(paramCount, 0);
  std::vector<WorkFloat> nextSol(paramCount, 0);
  std::vector<WorkFloat> Apk(paramCount, 0);

  WorkFloat dk = 0;
  for (int i = 0; i < paramCount; i++)
  {
    rk[i] = rhsVector[i];
    dk += rk[i] * rk[i];
  }
  WorkFloat eps       = dk / paramCount * tolerance_;
  pk             = rk;
  auto reachedTolerance = false;
  while (!reachedTolerance)
  {
    objectiveFn.applyOverlapMatrix(pk, Apk);
    for (int pm = 0; pm < paramCount; pm++)
      Apk[pm] += diag_shift_ * pk[pm];
    WorkFloat denom = std::inner_product(pk.begin(), pk.begin() + paramCount, Apk.begin(), WorkFloat(0));
    WorkFloat ak = dk / denom;

    WorkFloat nextResSq = 0;
    for (int i = 0; i < paramCount; i++)
    {
      nextSol[i] = xk[i] + ak * pk[i];
      nextRes[i] = rk[i] - ak * Apk[i];
      nextResSq += nextRes[i] * nextRes[i];
    }
    if (!(nextResSq / paramCount < eps || k == max_cutoff)) {
      WorkFloat bk = nextResSq / dk;
      for (int i = 0; i < paramCount; i++)
      {
        nextDir[i] = nextRes[i] + bk * pk[i];
        pk[i]   = nextDir[i];
        rk[i]   = nextRes[i];
        xk[i]   = nextSol[i];
        dk      = nextResSq;
      }
      k++;
    } else {
      reachedTolerance = true;
      break;
    }
  }

  matvec_ = std::move(Apk);
  cg_solution_  = std::move(nextSol);

  paramUpdate = cg_solution_;
  return k;
}

void KrylovSolver::queryNonlinearBounds(int& first, int& last, const ParamObjective& objectiveFn) const
{
  std::vector<int> types;
  objectiveFn.queryParamKinds(types);
  first = 0;
  last  = types.size();
  if (!(types[0] == optimize::LINEAR_COEFF)) {
    int i(types.size() - 1);
    while (i >= 0)
    {
      if (types[i] == optimize::LINEAR_COEFF)
        last = i;
      i--;
    }
  } else {
    int i(0);
    while (i < types.size())
    {
      if (types[i] == optimize::LINEAR_COEFF)
        first = i;
      i++;
    }
    first++;
  }
}

KrylovSolver::WorkFloat KrylovSolver::queryNonlinearScale(const ParamObjective& objectiveFn) const
{
  int first(0), last(0);
  queryNonlinearBounds(first, last, objectiveFn);
  if (first == last)
    return 1.0;
  WorkFloat scale_multiplier(1.0);
  WorkFloat xi(0.5);
  WorkFloat D(0.0);
  for (int i = first; i < last; i++)
    D += matvec_[i] * cg_solution_[i];
  scale_multiplier = (1 - xi) * D / ((1 - xi) + xi * std::sqrt(1 + D));
  scale_multiplier = 1.0 / (1.0 - scale_multiplier);
  return scale_multiplier;
}

}
