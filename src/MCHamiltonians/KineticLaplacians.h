

#ifndef SIMLIB_KINETIC_LAPLACIANS_H
#define SIMLIB_KINETIC_LAPLACIANS_H

#include "CPU/PosArrayOps.h"

namespace simlib
{
template<typename T, unsigned D>
inline T lap_term(const FixedVector<T, D>& g, T l)
{
  return dot(g, g) + l;
}

template<typename T, unsigned D>
inline T lap_term(const FixedVector<std::complex<T>, D>& g, const std::complex<T>& l)
{
  return l.real() + TinyVecDot<T, T, D>::apply(g, g);
}


template<typename T, unsigned D>
inline T lap_term_deriv(const FixedVector<T, D>& g, const FixedVector<T, D>& gg, const T l, const T gl, const T imag_deriv)
{
  return gl + l * imag_deriv + 2.0 * dot(g, gg) + dot(g, g) * imag_deriv;
}

template<typename T, unsigned D>
inline T lap_term_deriv(const FixedVector<std::complex<T>, D>& g,
                    const FixedVector<std::complex<T>, D>& gg,
                    const std::complex<T> l,
                    const std::complex<T> gl,
                    const std::complex<T> imag_deriv)
{
  std::complex<T> lap_times_imag                = l * imag_deriv;
  FixedVector<std::complex<T>, D> grad_times_imag = g * imag_deriv;

  return gl.real() + lap_times_imag.real() + 2.0 * TinyVecDot<T, T, D>::apply(g, gg) +
      TinyVecDot<T, T, D>::apply(g, grad_times_imag);
}

}
#endif
