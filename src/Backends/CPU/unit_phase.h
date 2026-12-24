


#ifndef SIMLIB_UNIT_PHASE_H
#define SIMLIB_UNIT_PHASE_H

#include <config.h>
#include <cmath>
#include <vector>
#include <complex>
#include "CPU/math.hpp"

template<typename T>
inline void eval_unit_phase(int n, const T* restrict phi, T* restrict cos_comp, T* restrict sin_comp)
{
  for (int i = 0; i < n; i++)
  {
    cos_comp[i] = std::cos(phi[i]);
    sin_comp[i] = std::sin(phi[i]);
  }
}
template<typename T>
inline void eval_unit_phase(int n, const T* restrict phi, std::complex<T>* restrict z)
{
  for (int i = 0; i < n; i++)
    z[i] = std::complex<T>(std::cos(phi[i]), std::sin(phi[i]));
}

template<typename T>
inline void eval_unit_phase(std::vector<T>& phi, std::vector<std::complex<T>>& z)
{
  eval_unit_phase(phi.size(), phi.data(), z.data());
}

#endif
