
#ifndef SIMLIB_LINE_SEARCH_1D_H
#define SIMLIB_LINE_SEARCH_1D_H

#include <algorithm>
#include <stdexcept>
#include <tuple>


template<typename T>
struct BracketTriple_t
{
  T a;
  T b;
  T c;
  bool result_ok;

  BracketTriple_t(T a1, T b1, T c1, bool is_successful = true) : a(a1), b(b1), c(c1), result_ok(is_successful) {}
};





template<class F, typename T>
BracketTriple_t<T> find_bracket(const F& f, T start_x, T search_ceiling = -1.0)
{
  T xa = start_x;
  T fa = f(xa);

  T xb = xa + 0.005;
  T fb = f(xb);

  if (fb > fa)
  {
    std::swap(xa, xb);
    std::swap(fa, fb);
  }

  bool has_limit = false;
  if (search_ceiling > 0.0)
  {
    has_limit = true;
  }
  T best_pos = xb;

  T bracket_step = 1.61 * (xb - xa);
  T xd   = xb + bracket_step;
  T fd   = f(xd);

  int cnt = 0;
  while (fb > fd)
  {
    T x_prev = xb;
    T f_prev = fb;
    xb     = xd;
    fb     = fd;
    xa     = x_prev;
    fa     = f_prev;
    xd += bracket_step;
    if (has_limit && (xd < 0.0 || xd > search_ceiling))
    {
      return BracketTriple_t<T>(best_pos, 0.0, 0.0, false);
    }


    fd = f(xd);

    if (cnt == 50)
    {
      bracket_step *= 5;
    }
    if (cnt == 100)
    {
      bracket_step *= 5;
    }
    if (cnt == 1000)
    {
      bracket_step *= 5;
    }
    if (cnt == 10000)
    {
      bracket_step *= 5;
    }
    cnt++;
    if (cnt == 100000)
    {
      throw std::runtime_error("Failed to bracket minimum");
    }
  }
  if (xa > xd)
    std::swap(xa, xd);
  return BracketTriple_t<T>(xa, xb, xd);
}



template<class F, typename T>
std::pair<T, T> minimize_bracketed(const F& f, BracketTriple_t<T>& bracket_triple)
{
  T xa = bracket_triple.a;
  T xb = bracket_triple.b;
  T xd = bracket_triple.c;
  T fb = f(xb);
  T xc = xb + 0.4 * (xd - xb);
  T fc = f(xc);

  T tol = 1e-5;
  while (std::abs(xa - xd) > tol * (std::abs(xb) + std::abs(xc)))
  {
    if (fb > fc)
    {
      xa = xb;
      xb = xa + 0.4 * (xd - xa);
      fb = f(xb);
      xc = xa + 0.6 * (xd - xa);
      fc = f(xc);
    }
    else
    {
      xd = xc;
      xb = xa + 0.4 * (xd - xa);
      fb = f(xb);
      xc = xa + 0.6 * (xd - xa);
      fc = f(xc);
    }
  }
  T min_value;
  T optimum_abscissa;
  if (fb < fc)
  {
    optimum_abscissa = xb;
  }
  else
  {
    optimum_abscissa = xc;
  }
  min_value = f(optimum_abscissa);
  return std::pair<T, T>(optimum_abscissa, min_value);
}

#endif
