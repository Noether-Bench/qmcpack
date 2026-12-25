
#ifndef SIMLIB_COMPLEX_SUPPORT_HPP
#define SIMLIB_COMPLEX_SUPPORT_HPP

#include <type_traits>
#include <complex>

namespace simlib
{
template<typename T>
struct ComplexTrait : public std::false_type
{};
template<typename T>
struct ComplexTrait<std::complex<T>> : public std::true_type
{};

template<typename T>
using ComplexGate = std::enable_if_t<ComplexTrait<T>::value, bool>;

template<typename T>
using RealTrait = std::is_floating_point<T>;

template<typename T>
using RealGate = std::enable_if_t<std::is_floating_point<T>::value, bool>;

template<typename T, typename = bool>
struct RealOf_impl
{};

template<typename T>
struct RealOf_impl<T, RealGate<T>>
{
  using value_type = T;
};

template<typename T>
struct RealOf_impl<T, ComplexGate<T>>
{
  using value_type = typename T::value_type;
};

template<typename T>
using RealOf = typename RealOf_impl<T>::value_type;

template<typename LOG_REAL, typename REFTYPE, typename = bool>
struct ValueAtPrecision_impl
{};

template<typename LOG_REAL, typename REFTYPE>
struct ValueAtPrecision_impl<LOG_REAL, REFTYPE, RealGate<REFTYPE>>
{
  using value_type = LOG_REAL;
};

template<typename LOG_REAL, typename REFTYPE>
struct ValueAtPrecision_impl<LOG_REAL, REFTYPE, ComplexGate<REFTYPE>>
{
  using value_type = std::complex<LOG_REAL>;
};

template<typename LOG_REAL, typename REFTYPE, typename = std::enable_if_t<std::is_floating_point<LOG_REAL>::value>>
using ValueAtPrecision = typename ValueAtPrecision_impl<LOG_REAL, REFTYPE>::value_type;

inline float conj(const float& c) { return c; }
inline double conj(const double& c) { return c; }
inline std::complex<float> conj(const std::complex<float>& c) { return std::conj(c); }
inline std::complex<double> conj(const std::complex<double>& c) { return std::conj(c); }
inline void assign_with_type_cast(const std::complex<double>& emitter, std::complex<double>& dest) { dest = emitter; }
inline void assign_with_type_cast(const std::complex<double>& emitter, double& dest) { dest = emitter.real(); }
inline void assign_with_type_cast(const std::complex<float>& emitter, std::complex<float>& dest) { dest = emitter; }
inline void assign_with_type_cast(const std::complex<float>& emitter, float& dest) { dest = emitter.real(); }

}

#endif
