

#ifndef SIMLIB_NRC_OPTIMIZATION_H
#define SIMLIB_NRC_OPTIMIZATION_H

#include <functional>
#include "ConfigDefs.h"

template<class T>
struct LineMinimizer
{
  using Result_t = T;

  int ITER_LIMIT;

  Result_t StepScaleMax;
  Result_t quadspacing;
  Result_t quadcenter;
  Result_t quarticStepCap;
  Result_t stepfraction;
  bool lastCostValid;
  bool TolIsAbsolute;

  int step_counter;

  LineMinimizer();

  virtual ~LineMinimizer() {}


  Result_t StepScale;
  Result_t MIN_ABS_TOL, GOLDEN_LOW_FRAC, TOL, MAX_GROWTH, EPS_FLOOR, GOLDEN_EXPAND;

  inline int SolveCubicRoots(double a, double b, double c, double d, double& x1, double& x2, double& x3);

  inline Result_t QuarticArgMin(std::vector<Result_t>& param_vec);


  bool lineSearchGrid(const std::function<Result_t(Result_t)>& costAtStep, int anchor_points, Result_t& zeroStepCost);

  bool lineSearchBracket(const std::function<Result_t(Result_t)>& costAtStep, Result_t stepCap = 1e9);

  inline void shift(Result_t& a, Result_t& b, Result_t& c, Result_t d)
  {
    a = b;
    b = c;
    c = d;
  }

  T brentLineMin(const std::function<Result_t(Result_t)>& costAtStep, Result_t ax, Result_t bx, Result_t cx, Result_t& minimum_location);

  /// left, mid and right trial values and the costs at them
  struct Bracket
  {
    Result_t left;
    Result_t mid;
    Result_t right;
    Result_t f_left;
    Result_t f_mid;
    Result_t f_right;
  };

  bool bracketMinimum(const std::function<Result_t(Result_t)>& costAtStep, Bracket& br, Result_t stepCap = 1e9);
};

extern template struct LineMinimizer<simlib::MCTraits::WorkFloatType>;

#endif
