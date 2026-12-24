

#ifndef CORE_FIXEDVECTOR_H
#define CORE_FIXEDVECTOR_H



#include <iomanip>
#include <cmath>
#include "ExprTree/ExprTree.h"
#include "CoreContainers/CoreFixedMeta.h"
#include "type_traits/complex_support.hpp"

namespace simlib
{
template<class T, unsigned D>
struct FixedVector
{
  using Elem_t = T;
  enum
  {
    NumStored = D
  };
  T X[NumStored];

  inline FixedVector()
  {
    for (size_t d = 0; d < D; ++d)
      X[d] = T(0);
  }

  inline FixedVector(const FixedVector& rhs) = default;

  inline FixedVector(FixedVector&& rhs) = default;

  template<class T1>
  inline FixedVector(const FixedVector<T1, D>& rhs)
  {
    for (size_t d = 0; d < D; ++d)
      X[d] = rhs[d];
  }

  inline FixedVector(const T& x00)
  {
    for (size_t d = 0; d < D; ++d)
      X[d] = x00;
  }

  inline FixedVector(const T& x00, const T& x01)
  {
    X[0] = x00;
    X[1] = x01;
  }
  inline FixedVector(const T& x00, const T& x01, const T& x02)
  {
    X[0] = x00;
    X[1] = x01;
    X[2] = x02;
  }
  inline FixedVector(const T& x00, const T& x01, const T& x02, const T& x03)
  {
    X[0] = x00;
    X[1] = x01;
    X[2] = x02;
    X[3] = x03;
  }

  inline FixedVector(const T* restrict base, int offset)
  {
#pragma unroll
    for (int i = 0; i < D; ++i)
      X[i] = base[i * offset];
  }

  inline int size() const { return D; }

  inline FixedVector& operator=(const FixedVector& rhs) = default;
  inline FixedVector& operator=(FixedVector&& rhs) = default;

  template<class T1>
  inline FixedVector<T, D>& operator=(const FixedVector<T1, D>& rhs)
  {
    for (size_t d = 0; d < D; ++d)
      X[d] = rhs[d];
    return *this;
  }

  inline FixedVector<T, D>& operator=(const T& rhs)
  {
    for (size_t d = 0; d < D; ++d)
      X[d] = rhs;
    return *this;
  }

  inline Elem_t& operator[](unsigned int i) { return X[i]; }
  inline const Elem_t& operator[](unsigned int i) const { return X[i]; }
  inline Elem_t* data() { return X; }
  inline const Elem_t* data() const { return X; }
  inline Elem_t* begin() { return X; }
  inline const Elem_t* begin() const { return X; }
  inline Elem_t* end() { return X + D; }
  inline const Elem_t* end() const { return X + D; }

  FixedVector operator-() const
  {
    FixedVector invert_tensor;
    for (size_t d = 0; d < D; ++d)
      invert_tensor[d] = -X[d];
    return invert_tensor;
  }

  bool operator==(const FixedVector<T, D>& rhs_object) const
  {
    for (int i = 0; i < D; ++i)
    {
      if ((*this)[i] != rhs_object[i])
        return false;
    }
    return true;
  }

  bool operator!=(const FixedVector<T, D>& rhs_object) const
  {
    for (int i = 0; i < D; ++i)
    {
      if ((*this)[i] == rhs_object[i])
        return false;
    }
    return true;
  }
};

CORE_META_ACCUM_OPERATORS(FixedVector, operator+=, ActSumInto)
CORE_META_ACCUM_OPERATORS(FixedVector, operator-=, ActDifferenceInto)
CORE_META_ACCUM_OPERATORS(FixedVector, operator*=, ActProductInto)
CORE_META_ACCUM_OPERATORS(FixedVector, operator/=, ActRatioInto)

CORE_META_BINARY_OPERATORS(FixedVector, operator+, ActSum)
CORE_META_BINARY_OPERATORS(FixedVector, operator-, ActDifference)
CORE_META_BINARY_OPERATORS(FixedVector, operator*, ActProduct)
CORE_META_BINARY_OPERATORS(FixedVector, operator/, ActRatio)

template<class T1, class T2, unsigned D>
inline typename BinaryResult<T1, T2, ActProduct>::Elem_t dot(const FixedVector<T1, D>& lhs, const FixedVector<T2, D>& rhs)
{
  return DotDispatch<FixedVector<T1, D>, FixedVector<T2, D>>::apply(lhs, rhs);
}


template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> vectorProduct(const FixedVector<T1, D>& lhs,
                                                                              const FixedVector<T2, D>& rhs)
{
  return VecProdDispatch<FixedVector<T1, D>, FixedVector<T2, D>>::apply(lhs, rhs);
}


template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dyadicProduct(const FixedVector<T1, D>& lhs,
                                                                                 const FixedVector<T2, D>& rhs)
{
  return DyadicDispatch<FixedVector<T1, D>, FixedVector<T2, D>>::apply(lhs, rhs);
}

template<class T>
struct printFixedVector
{};

template<class T, unsigned D>
struct printFixedVector<FixedVector<T, D>>
{
  inline static void print(std::ostream& os, const FixedVector<T, D>& r)
  {
    for (int d = 0; d < D; d++)
      if constexpr(ComplexTrait<T>::value)
	os << std::setw(18) << std::setprecision(10) << r[d];
      else if constexpr(RealTrait<T>::value)
	if (FP_ZERO == std::fpclassify(r[d]))
	  os << std::setw(18) << std::setprecision(10) << 0;
	else
	  os << std::setw(18) << std::setprecision(10) << r[d];
      else
	os << r[d];
  }
};

template<class T, unsigned D>
std::ostream& operator<<(std::ostream& out, const FixedVector<T, D>& rhs)
{
  printFixedVector<FixedVector<T, D>>::print(out, rhs);
  return out;
}

template<class T, unsigned D>
std::istream& operator>>(std::istream& is, FixedVector<T, D>& rhs)
{
  for (int i = 0; i < D; i++)
    is >> rhs[i];
  return is;
}
}

#endif
