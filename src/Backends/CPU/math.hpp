

#ifndef SIMLIB_STDLIB_PORT_H
#define SIMLIB_STDLIB_PORT_H
#include <config.h>
#include <cmath>
#include <limits>
#include <type_traits>


namespace simlib
{


inline void sincos(double a, double* restrict s, double* restrict c) { ::sincos(a, s, c); }

inline void sincos(float a, float* restrict s, float* restrict c)
{
  ::sincosf(a, s, c);
}


inline int pow(int i, int n) { return static_cast<int>(std::pow(static_cast<double>(i), n)); }

template<typename T, typename = typename std::enable_if<std::is_floating_point<T>::value>::type>
inline bool iszero(T a)
{
  return std::fpclassify(a) == FP_ZERO;
}

bool isnan(float);
bool isnan(double);

bool isfinite(float);
bool isfinite(double);

bool isinf(float);
bool isinf(double);

template<typename T>
struct numeric_limits : public std::numeric_limits<T>
{};

template<>
struct numeric_limits<float> : public std::numeric_limits<float>
{
  static float infinity();
  static float quiet_NaN();
};

template<>
struct numeric_limits<double> : public std::numeric_limits<double>
{
  static double infinity();
  static double quiet_NaN();
};

template<typename T>
inline T infinity()
{
  return numeric_limits<T>::infinity();
}

template<typename T>
inline T quiet_NaN()
{
  return numeric_limits<T>::quiet_NaN();
}

}

#endif
