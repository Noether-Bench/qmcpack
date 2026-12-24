

#ifndef SIMLIB_ORBITALTYPETRAITS_H
#define SIMLIB_ORBITALTYPETRAITS_H

#include "ConfigDefs.h"
#include "type_traits/complex_support.hpp"
#include "CoreSoA/SoaStorage.h"
#include "CoreContainers/CoreMatrix.h"

namespace simlib
{
struct NullGrid
{
  inline void findCell(double r) {}
  NullGrid* makeReplica() const { return new NullGrid; }
};

using NlmsTuple = FixedVector<int, 4>;

enum
{
  q_n = 0,
  q_l,
  q_m,
  q_s
};

template<typename T>
struct OrbitalTypeTraits
{
  enum
  {
    DIM = CORE_DIM
  };
  using WorkFloatType       = RealOf<T>;
  using ValueType      = T;
  using IndexInteger      = int;
  using PointVec        = FixedVector<WorkFloatType, DIM>;
  using SpatialDeriv       = FixedVector<ValueType, DIM>;
  using SecondDerivType       = FullTensor<ValueType, DIM>;
  using SpatialTensor     = FullTensor<ValueType, DIM>;
  using GradOfHessType   = FixedVector<FullTensor<ValueType, DIM>, DIM>;
  using IndexList    = Vector<IndexInteger>;
  using OrbitalValues    = Vector<ValueType>;
  using OrbitalValueTable    = Table2D<ValueType>;
  using OrbitalGradients     = Vector<SpatialDeriv>;
  using OrbitalGradTable     = Table2D<SpatialDeriv>;
  using SecondDerivVector     = Vector<SecondDerivType>;
  using SecondDerivMatrix     = Table2D<SecondDerivType>;
  using GradOfHessVector = Vector<GradOfHessType>;
  using GradOfHessMatrix = Table2D<GradOfHessType>;
  using VDLVector      = SoaStorage<ValueType, DIM + 2>;
};

template<typename T>
inline std::complex<T> valueToLogPsi(const std::complex<T>& log_amplitude)
{ return std::log(log_amplitude); }

template<typename T>
inline std::complex<T> valueToLogPsi(const T log_amplitude)
{ return std::log(std::complex<T>(log_amplitude)); }

template<typename T>
struct LogValueConverter
{
  template<typename T1>
  inline static T transformCoords(const std::complex<T1>& log_amplitude)
  { return std::real(std::exp(log_amplitude)); }
};

template<typename T>
struct LogValueConverter<std::complex<T>>
{
  template<typename T1, typename = std::enable_if_t<!std::is_same<T, T1>::value>>
  inline static std::complex<T> transformCoords(const std::complex<T1>& log_amplitude)
  {
    std::complex<T> tmp(std::real(log_amplitude), std::imag(log_amplitude));
    return std::exp(tmp);
  }

  inline static std::complex<T> transformCoords(const std::complex<T>& log_amplitude) { return std::exp(log_amplitude); }
};

}

#endif
