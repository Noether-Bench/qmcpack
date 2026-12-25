

#include "LineMinimizer.h"
#include "ConfigDefs.h"
#include "MathKernels/LeastSquaresSolve.h"
#include "CoreContainers/CoreMatrix.h"

template<class T>
struct sign_transfer
{};

template<>
struct sign_transfer<double>
{
  inline static double apply(double a, double b) { return (!((b > 0.0)) ? (-std::abs(a)) : (std::abs(a))); }
};

template<>
struct sign_transfer<float>
{
  inline static float apply(float a, float b) { return (b > 0.0) ? std::abs(a) : -std::abs(a); }
};

template<class T>
LineMinimizer<T>::LineMinimizer()
{
  ITER_LIMIT            = 100;
  MIN_ABS_TOL             = 1.0e-10;
  GOLDEN_LOW_FRAC            = 0.3819660e0;
  GOLDEN_EXPAND             = 1.618034e0;
  TOL              = 2.0e-4;
  MAX_GROWTH           = 100.0;
  EPS_FLOOR             = std::numeric_limits<T>::epsilon();
  StepScaleMax        = 0.02;
  step_counter     = 0;
  quadspacing         = 0.01;
  quadcenter       = 0.0;
  quarticStepCap = 2.0;
  stepfraction         = 0.25;
  lastCostValid     = true;
  TolIsAbsolute       = false;
}

template<class T>
inline int LineMinimizer<T>::SolveCubicRoots(double a, double b, double c, double d, double& x1, double& x2, double& x3)
{
  double A = b / a;
  double B = c / a;
  double C = d / a;
  double Q = (A * A - 3.0 * B) / 9.0;
  double R = (2.0 * A * A * A - 9.0 * A * B + 27.0 * C) / 54.0;
  if ((R * R) < (Q * Q * Q))
  {
    double theta    = acos(R / sqrt(Q * Q * Q));
    double doubleSqrtQ = 2.0 * sqrt(Q);
    double inv_three    = 1.0 / 3.0;
    double depressed_shift   = inv_three * A;
    x1              = -doubleSqrtQ * cos(inv_three * theta) - depressed_shift;
    x2              = -doubleSqrtQ * cos(inv_three * (theta + 2.0 * M_PI)) - depressed_shift;
    x3              = -doubleSqrtQ * cos(inv_three * (theta - 2.0 * M_PI)) - depressed_shift;
    return 3;
  }
  else
  {
    double D  = -Q * Q * Q + R * R;
    double u  = cbrt(-R + sqrt(D));
    double v  = cbrt(-R - sqrt(D));
    double y1 = u + v;
    x1        = y1 - A / 3.0;
    return 1;
  }
}

template<class T>
inline typename LineMinimizer<T>::Result_t LineMinimizer<T>::QuarticArgMin(std::vector<Result_t>& param_vec)
{
  double a, b, c, d;
  a = 4.0 * param_vec[4];
  b = 3.0 * param_vec[3];
  c = 2.0 * param_vec[2];
  d = param_vec[1];
  double x1, x2, x3;
  int root_count = SolveCubicRoots(a, b, c, d, x1, x2, x3);
  if (root_count == 1)
    return x1;
  else
  {
    double v1 = param_vec[0] + param_vec[1] * x1 + param_vec[2] * x1 * x1 + param_vec[3] * x1 * x1 * x1 + param_vec[4] * x1 * x1 * x1 * x1;
    double v2 = param_vec[0] + param_vec[1] * x2 + param_vec[2] * x2 * x2 + param_vec[3] * x2 * x2 * x2 + param_vec[4] * x2 * x2 * x2 * x2;
    double v3 = param_vec[0] + param_vec[1] * x3 + param_vec[2] * x3 * x3 + param_vec[3] * x3 * x3 * x3 + param_vec[4] * x3 * x3 * x3 * x3;
    if (v1 < v2 && v1 < v3)
      return x1;
    if (v2 < v1 && v2 < v3)
      return x2;
    if (v3 < v1 && v3 < v2)
      return x3;
    return x1;
  }
}

template<class T>
bool LineMinimizer<T>::lineSearchGrid(const std::function<Result_t(Result_t)>& costAtStep,
                                           int anchor_points,
                                           Result_t& zeroStepCost)
{
  std::vector<Result_t> x(anchor_points), y(anchor_points), param_vec(5);
  simlib::Table2D<Result_t> S(anchor_points, 5);
  for (int i = 0; i < anchor_points; i++)
    x[i] = Result_t(i - 1) * quadspacing;
  Result_t base_cost;
  std::vector<bool> evalFailed(anchor_points, false);
  int failCount(0);
  lastCostValid = true;
  y[0]         = costAtStep(x[0]);
  if (!lastCostValid)
  {
    evalFailed[0] = true;
    failCount++;
  }
  y[1] = zeroStepCost;
  y[2] = costAtStep(x[2]);
  if (!lastCostValid)
  {
    evalFailed[2] = true;
    failCount++;
  }
  for (int j = 0; j < 5; j++)
  {
    S(2, j) = std::pow(x[2], j);
    S(1, j) = 0.0;
    S(0, j) = std::pow(x[0], j);
  }
  if (y[0] < y[1])
    for (int i = 3; i < anchor_points; i++)
      x[i] *= -1.0;
  else if ((y[0] > y[1]) && (y[2] > y[1]))
  {
    Result_t stp = x[2] - x[0];
    for (int i = 1; i < anchor_points - 2; i++)
      x[i] = x[0] + 1.0 * i * stp;
  }
  for (int i = 3; i < anchor_points; i++)
  {
    y[i] = costAtStep(x[i]);
    if (!lastCostValid)
    {
      evalFailed[i] = true;
      failCount++;
    }
    for (int j = 0; j < 5; j++)
      S(i, j) = std::pow(x[i], j);
  }
  base_cost = y[1];
  if (failCount > 0)
  {
    int valid_count(anchor_points - failCount);
    if (valid_count >= 5)
    {
      std::vector<Result_t> xp(valid_count), yp(valid_count);
      simlib::Table2D<Result_t> Sp(valid_count, 5);
      for (int i = 0, ip = 0; i < anchor_points; i++)
      {
        if (!evalFailed[i])
        {
          yp[ip] = y[i];
          xp[ip] = x[i];
          for (int j = 0; j < 5; j++)
            Sp(ip, j) = S(i, j);
          ip++;
        }
      }
      x            = xp;
      y            = yp;
      S            = Sp;
      lastCostValid = true;
    }
    else
      lastCostValid = false;
  }
  if (lastCostValid)
  {
    simlib::LeastSquaresSolve(y, S, param_vec);
    StepScale = QuarticArgMin(param_vec);
    if (std::abs(StepScale) > quarticStepCap || simlib::isnan(StepScale) || (StepScale == 0.0))
      return lineSearchBracket(costAtStep, quarticStepCap);
    zeroStepCost = costAtStep(StepScale);
    if (simlib::isnan(zeroStepCost) || zeroStepCost > base_cost)
      return lineSearchBracket(costAtStep, quarticStepCap);
  }
  else
  {
    return false;
  }
  step_counter++;
  return true;
}

template<class T>
bool LineMinimizer<T>::lineSearchBracket(const std::function<Result_t(Result_t)>& costAtStep, Result_t stepCap)
{
  Bracket triple{0, StepScaleMax, 0, 0, 0, 0};
  bool result_ok = true;
  lastCostValid = true;
  simlib::run_log() << "Before:  ax = " << triple.left << "  bx=" << triple.mid << "  cx=" << triple.right << std::endl;
  result_ok = bracketMinimum(costAtStep, triple, stepCap);
  if ((!result_ok && !lastCostValid) || (result_ok && !lastCostValid))
  {
    StepScale = 0.0;
    simlib::run_log() << "Problems bracketing minimum.\n";
    return false;
  }
  else if (!result_ok && lastCostValid)
  {
    StepScale = triple.mid;
    simlib::run_log() << "Problems bracketing minimum. Lower Value returned.\n";
    return false;
  }
  simlib::run_log() << "After:  ax = " << triple.left << "  bx=" << triple.mid << "  cx=" << triple.right << std::endl;
  StepScale      = 0.0e0;
  Result_t ep = brentLineMin(costAtStep, triple.left, triple.mid, triple.right, StepScale);
  if (lastCostValid)
  {
    simlib::run_log() << "Minimum found at lambda = " << StepScale << std::endl;
    if (std::abs(StepScale) < EPS_FLOOR)
      return false;
    else
      return true;
  }
  else
  {
    StepScale = 0.0;
    simlib::run_log() << "Problems bracketing minimum.\n";
    return false;
  }
}

template<class T>
T LineMinimizer<T>::brentLineMin(const std::function<Result_t(Result_t)>& costAtStep,
                               Result_t ax,
                               Result_t bx,
                               Result_t cx,
                               Result_t& minimum_location)
{
  Result_t a, b, scratch_buf, fu, fv, fw, fx, p, q, r, step_tol, step_tol_x2, u, v, w, x, xm;
  Result_t e = 0.0, d = 0.0;
  lastCostValid = true;
  a            = ((ax < cx) ? ax : cx);
  b            = ((ax > cx) ? ax : cx);
  x = w = v = bx;
  fw = fv = fx = costAtStep(x);
  if (!lastCostValid)
    return 0.0;
  for (int iter = 1; iter <= ITER_LIMIT; iter++)
  {
    xm = 0.5 * (a + b);
    if (TolIsAbsolute)
    {
      step_tol_x2 = 2.0 * (step_tol = TOL);
      if (std::abs(x - xm) <= step_tol_x2)
      {
        minimum_location = x;
        return fx;
      }
    }
    else
    {
      step_tol_x2 = 2.0 * (step_tol = TOL * std::abs(x) + MIN_ABS_TOL);
      if (std::abs(x - xm) <= (step_tol_x2 - 0.5 * (b - a)))
      {
        minimum_location = x;
        return fx;
      }
    }
    if (std::abs(e) > step_tol)
    {
      r = (x - w) * (fx - fv);
      q = (x - v) * (fx - fw);
      p = (x - v) * q - (x - w) * r;
      q = 2.0 * (q - r);
      if (q > 0.0)
        p = -p;
      q     = std::abs(q);
      scratch_buf = e;
      e     = d;
      if (std::abs(p) >= std::abs(0.5 * q * scratch_buf) || p <= q * (a - x) || p >= q * (b - x))
        d = GOLDEN_LOW_FRAC * (e = (x >= xm ? a - x : b - x));
      else
      {
        d = p / q;
        u = x + d;
        if (u - a < step_tol_x2 || b - u < step_tol_x2)
          d = sign_transfer<T>::apply(step_tol, xm - x);
      }
    }
    else
    {
      d = GOLDEN_LOW_FRAC * (e = (x >= xm ? a - x : b - x));
    }
    u  = (std::abs(d) >= step_tol ? x + d : x + sign_transfer<T>::apply(step_tol, d));
    fu = costAtStep(u);
    if (!lastCostValid)
      return 0.0;
    if (fu <= fx)
    {
      if (u >= x)
        a = x;
      else
        b = x;
      shift(v, w, x, u);
      shift(fv, fw, fx, fu);
    }
    else
    {
      if (u < x)
        a = u;
      else
        b = u;
      if (fu <= fw || w == x)
      {
        v  = w;
        w  = u;
        fv = fw;
        fw = fu;
      }
      else if (fu <= fv || v == x || v == w)
      {
        v  = u;
        fv = fu;
      }
    }
  }
  minimum_location = x;
  return fx;
}

template<class T>
bool LineMinimizer<T>::bracketMinimum(const std::function<Result_t(Result_t)>& costAtStep, Bracket& br, Result_t stepCap)
{
  Result_t bracket_limit, u, r, q, fu, dum = 0.0e0;
  lastCostValid = true;
  br.f_left = costAtStep(br.left);
  if (!lastCostValid)
    return false;
  br.f_mid = costAtStep(br.mid);
  if (!lastCostValid)
  {
    lastCostValid = true;
    br.mid = br.left;
    return false;
  }

  if (br.f_mid > br.f_left)
  {
    shift(dum, br.left, br.mid, dum);
    shift(dum, br.f_mid, br.f_left, dum);
  }
  br.right = br.mid + GOLDEN_EXPAND * (br.mid - br.left);
  br.f_right = costAtStep(br.right);
  if (!lastCostValid)
  {
    lastCostValid = true;
    return false;
  }
  while (br.f_mid > br.f_right)
  {
    r = (br.mid - br.left) * (br.f_mid - br.f_right);
    q = (br.mid - br.right) * (br.f_mid - br.f_left);
    u    = (br.mid) - ((br.mid - br.right) * q - (br.mid - br.left) * r) / (2.0 * sign_transfer<T>::apply(std::max<T>(std::abs(q - r), EPS_FLOOR), q - r));
    bracket_limit = (br.mid) + MAX_GROWTH * (br.right - br.mid);
    if ((br.mid - u) * (u - br.right) > 0.0)
    {
      fu = costAtStep(u);
      if (!lastCostValid)
      {
        lastCostValid = true;
        return false;
      }
      if (fu < br.f_right)
      {
        br.left = br.mid;
        br.mid = u;
        br.f_left = br.f_mid;
        br.f_mid = fu;
        return true;
      }
      if (fu > br.f_mid)
      {
        br.right = u;
        br.f_right = fu;
        return true;
      }
      u  = br.right + GOLDEN_EXPAND * (br.right - br.mid);
      fu = costAtStep(u);
      if (!lastCostValid)
      {
        br.mid = br.right;
        lastCostValid = true;
        return false;
      }
    }
    else if ((br.right - u) * (u - bracket_limit) > 0.0)
    {
      fu = costAtStep(u);
      if (!lastCostValid)
      {
        br.mid = br.right;
        lastCostValid = true;
        return false;
      }
      if (fu < br.f_right)
      {
        shift(br.mid, br.right, u, br.right + GOLDEN_EXPAND * (br.right - br.mid));
        shift(br.f_mid, br.f_right, fu, costAtStep(u));
        if (!lastCostValid)
        {
          br.mid = br.right;
          lastCostValid = true;
          return false;
        }
      }
    }
    else if ((u - bracket_limit) * (bracket_limit - br.right) >= 0.0)
    {
      u  = bracket_limit;
      fu = costAtStep(u);
      if (!lastCostValid)
      {
        br.mid = br.right;
        lastCostValid = true;
        return false;
      }
    }
    else
    {
      u  = br.right + GOLDEN_EXPAND * (br.right - br.mid);
      fu = costAtStep(u);
      if (!lastCostValid)
      {
        br.mid = br.right;
        lastCostValid = true;
        return false;
      }
    }
    shift(br.left, br.mid, br.right, u);
    shift(br.f_left, br.f_mid, br.f_right, fu);
    if ((std::abs(br.left) > stepCap) and (std::abs(br.mid) > stepCap) and (std::abs(br.right) > stepCap))
      return false;
  }
  return true;
}

template struct LineMinimizer<simlib::MCTraits::WorkFloatType>;
