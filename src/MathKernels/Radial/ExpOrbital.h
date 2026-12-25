

#ifndef SIMLIB_EXP_ORBITAL_H
#define SIMLIB_EXP_ORBITAL_H
#include <cmath>

template<class T>
struct ExpNormalizer
{
  static_assert(std::is_floating_point<T>::value, "T must be a float point type");
  std::vector<T> FactorialTable;

  explicit ExpNormalizer(int upper_index = 1) { set(upper_index); }

  inline void set(int upper_index)
  {
    int n = 2 * upper_index + 2;
    FactorialTable.resize(n + 1);
    FactorialTable[0] = 1.0;
    for (int i = 1; i < n + 1; i++)
      FactorialTable[i] = FactorialTable[i - 1] * static_cast<T>(i);
  }

  inline T operator()(int n, T decay_rate)
  {
    return 1.0 / sqrt(FactorialTable[2 * n + 2] / pow(2.0 * decay_rate, 2 * n + 3));
  }
};


template<class T>
struct PowerExpOrbital
{
  static_assert(std::is_floating_point<T>::value, "T must be a float point type");
  using component_type = T;

  int ID;
  int N;
  int RadialExponent;
  component_type Z;
  component_type NormConst;
  component_type Y, dY, d2Y, d3Y;

  PowerExpOrbital() : N(-1), RadialExponent(0), Z(1.0), NormConst(1.0) {}

  explicit PowerExpOrbital(int radial_exponent, component_type z, component_type norm) : N(-1), RadialExponent(radial_exponent), Z(z), NormConst(norm) {}

  explicit PowerExpOrbital(int n, int l, component_type z) : N(n), RadialExponent(n - l - 1), Z(z) { reset(); }

  inline component_type tally_walker_energies(component_type r, component_type inv_radius) { return Y = NormConst * pow(r, RadialExponent) * exp(-Z * r); }

  inline component_type tally_walker_energies(component_type r, component_type inv_radius, component_type& radial_gradient_out, component_type& second_deriv)
  {
    component_type rnl = NormConst * exp(-Z * r);
    if (RadialExponent == 0)
    {
      radial_gradient_out  = -Z * rnl;
      second_deriv = rnl * Z * Z;
    }
    else
    {
      rnl *= pow(r, RadialExponent);
      component_type x = RadialExponent * inv_radius - Z;
      radial_gradient_out        = rnl * x;
      second_deriv       = rnl * (x * x - RadialExponent * inv_radius * inv_radius);
    }
    return rnl;
  }

  inline component_type tally_walker_energies(component_type r, component_type inv_radius, component_type& radial_gradient_out, component_type& second_deriv, component_type& third_deriv)
  {
    component_type rnl = NormConst * exp(-Z * r);
    if (RadialExponent == 0)
    {
      radial_gradient_out  = -Z * rnl;
      second_deriv = rnl * Z * Z;
      third_deriv = -second_deriv * Z;
    }
    else
    {
      rnl *= pow(r, RadialExponent);
      component_type x = RadialExponent * inv_radius - Z;
      radial_gradient_out        = rnl * x;
      second_deriv       = rnl * (x * x - RadialExponent * inv_radius * inv_radius);
      third_deriv       = rnl * (x * x * x + (2.0 * inv_radius - 3.0 * x) * RadialExponent * inv_radius * inv_radius);
    }
    return rnl;
  }

  inline void reset()
  {
    if (N > 0)
    {
      ExpNormalizer<T> normalizer(N);
      NormConst = normalizer(N - 1, Z);
    }
  }

  inline void setgridpoint(component_type r) {}

  inline void computeValueDerivs(component_type r, component_type inv_radius) { Y = tally_walker_energies(r, inv_radius, dY, d2Y); }

  inline component_type f(component_type r) { return exp(-Z * r) * NormConst * pow(r, RadialExponent); }

  inline component_type df(component_type r)
  {
    component_type rnl = exp(-Z * r) * NormConst;
    if (RadialExponent == 0)
    {
      return -Z * rnl;
    }
    else
    {
      return rnl * pow(r, RadialExponent) * (RadialExponent / r - Z);
    }
  }
};

template<class T>
struct RadialExpOrbital
{
  static_assert(std::is_floating_point<T>::value, "T must be a float point type");
  using component_type = T;
  int RadialOrder;
  T Z;
  T NormConst;
  T Y, dY, d2Y;
  RadialExpOrbital() : RadialOrder(0), Z(1.0), NormConst(1.0) {}

  RadialExpOrbital(int n, double z, double norm = 1.0) : RadialOrder(n - 1), Z(z), NormConst(norm) {}

  inline T tally_walker_energies(T r) { return pow(r, RadialOrder) * exp(-Z * r) * NormConst; }

  inline T tally_walker_energies(T r, T inv_radius, T& radial_gradient_out, T& second_deriv)
  {
    T rnl = pow(r, RadialOrder) * exp(-Z * r) * NormConst;
    T x   = RadialOrder * inv_radius - Z;
    radial_gradient_out  = rnl * x;
    second_deriv = rnl * (x * x - RadialOrder * inv_radius * inv_radius);
    return rnl;
  }

  inline void setgridpoint(T r) {}

  inline void computeValueDerivs(T r, T inv_radius) { Y = tally_walker_energies(r, inv_radius, dY, d2Y); }

  inline T f(T r) const { return pow(r, RadialOrder) * exp(-Z * r) * NormConst; }

  inline T df(T r) const
  {
    T rnl = pow(r, RadialOrder) * exp(-Z * r) * NormConst;
    return (RadialOrder / r - Z) * rnl;
  }
};


#endif
