

#ifndef SIMLIB_GRID_ELEM_TRAITS_H
#define SIMLIB_GRID_ELEM_TRAITS_H
#include <vector>
#include <complex>
#include <limits>

enum
{
  UNIFORM_1DGRID,
  GEOMETRIC_1DGRID,
  GEOMETRIC_ORIGIN_1DGRID,
  TABULATED_1DGRID
};

enum
{
  PERIODIC_CONSTRAINTS,
  SLOPE_CONSTRAINTS,
  ZERO_SECOND_DERIV_BC
};

template<class T>
struct GridElemTraits
{};

template<>
struct GridElemTraits<double>
{
  using coord_type = double;
  using value_type = double;
};

template<>
struct GridElemTraits<std::complex<double>>
{
  using coord_type = double;
  using value_type = std::complex<double>;
};

template<>
struct GridElemTraits<float>
{
  using coord_type = float;
  using value_type = float;
};

template<>
struct GridElemTraits<std::complex<float>>
{
  using coord_type = float;
  using value_type = std::complex<float>;
};
#endif
