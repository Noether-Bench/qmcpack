

#ifndef CORE_FULLTENSOR_H
#define CORE_FULLTENSOR_H

#include "ExprTree/ExprTree.h"
#include "CoreContainers/CoreFixedMeta.h"


namespace simlib
{
template<class T, unsigned D>
class SymmetricTensor;
template<class T, unsigned D>
class SkewTensor;


template<class T, unsigned D>
class FullTensor
{
public:
  using Elem_t = T;
  enum
  {
    IndexRank = 2
  };
  enum
  {
    NumStored = D * D
  };

  inline FullTensor()
  {
    for (size_t d = 0; d < NumStored; ++d)
      X[d] = T(0);
  }

  class SkipInitTag
  {};
  inline FullTensor(SkipInitTag) {}

  inline FullTensor(const FullTensor& rhs) = default;

  template<class T1>
  inline FullTensor(const FullTensor<T1, D>& rhs)
  {
    for (size_t d = 0; d < NumStored; ++d)
      X[d] = rhs[d];
  }

  inline FullTensor(const T& x00)
  {
    for (size_t d = 0; d < NumStored; ++d)
      X[d] = x00;
  }

  FullTensor(const T& x00, const T& x10, const T& x01, const T& x11)
  {
    X[0] = x00;
    X[1] = x10;
    X[2] = x01;
    X[3] = x11;
  }

  FullTensor(const T& x00,
         const T& x10,
         const T& x20,
         const T& x01,
         const T& x11,
         const T& x21,
         const T& x02,
         const T& x12,
         const T& x22)
  {
    X[0] = x00;
    X[1] = x10;
    X[2] = x20;
    X[3] = x01;
    X[4] = x11;
    X[5] = x21;
    X[6] = x02;
    X[7] = x12;
    X[8] = x22;
  }

  FullTensor(const SymmetricTensor<T, D>&);

  FullTensor(const SkewTensor<T, D>&);

  ~FullTensor(){};

  inline FullTensor& operator=(const FullTensor& rhs) = default;

  template<class T1>
  inline FullTensor<T, D>& operator=(const FullTensor<T1, D>& rhs)
  {
    AssignDispatch<FullTensor<T, D>, FullTensor<T1, D>, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }

  inline FullTensor<T, D>& operator=(const T& rhs)
  {
    AssignDispatch<FullTensor<T, D>, T, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }

  inline void setDiagonal(const T& rhs)
  {
    for (int i = 0; i < D; i++)
      (*this)(i, i) = rhs;
  }

  inline void addToDiagonal(T rhs)
  {
    for (int i = 0; i < D; i++)
      (*this)(i, i) += rhs;
  }

  inline FixedVector<T, D> getRowVec(unsigned int i)
  {
    FixedVector<T, D> res;
    for (int j = 0; j < D; j++)
      res[j] = X[i * D + j];
    return res;
  }

  inline FixedVector<T, D> getColumnVec(unsigned int i)
  {
    FixedVector<T, D> res;
    for (int j = 0; j < D; j++)
      res[j] = X[j * D + i];
    return res;
  }

  template<class T1>
  inline FullTensor<T, D>& operator+=(const FullTensor<T1, D>& rhs)
  {
    AssignDispatch<FullTensor<T, D>, FullTensor<T1, D>, ActSumInto>::apply(*this, rhs, ActSumInto());
    return *this;
  }

  inline FullTensor<T, D>& operator+=(const T& rhs)
  {
    AssignDispatch<FullTensor<T, D>, T, ActSumInto>::apply(*this, rhs, ActSumInto());
    return *this;
  }

  template<class T1>
  inline FullTensor<T, D>& operator-=(const FullTensor<T1, D>& rhs)
  {
    AssignDispatch<FullTensor<T, D>, FullTensor<T1, D>, ActDifferenceInto>::apply(*this, rhs, ActDifferenceInto());
    return *this;
  }

  inline FullTensor<T, D>& operator-=(const T& rhs)
  {
    AssignDispatch<FullTensor<T, D>, T, ActDifferenceInto>::apply(*this, rhs, ActDifferenceInto());
    return *this;
  }

  template<class T1>
  inline FullTensor<T, D>& operator*=(const FullTensor<T1, D>& rhs)
  {
    AssignDispatch<FullTensor<T, D>, FullTensor<T1, D>, ActProductInto>::apply(*this, rhs, ActProductInto());
    return *this;
  }

  inline FullTensor<T, D>& operator*=(const T& rhs)
  {
    AssignDispatch<FullTensor<T, D>, T, ActProductInto>::apply(*this, rhs, ActProductInto());
    return *this;
  }

  template<class T1>
  inline FullTensor<T, D>& operator/=(const FullTensor<T1, D>& rhs)
  {
    AssignDispatch<FullTensor<T, D>, FullTensor<T1, D>, ActRatioInto>::apply(*this, rhs, ActRatioInto());
    return *this;
  }

  inline FullTensor<T, D>& operator/=(const T& rhs)
  {
    AssignDispatch<FullTensor<T, D>, T, ActRatioInto>::apply(*this, rhs, ActRatioInto());
    return *this;
  }

  inline int len() const { return NumStored; }

  inline int size() const { return NumStored; }

  inline Elem_t& operator[](unsigned int i) { return X[i]; }

  inline Elem_t operator[](unsigned int i) const { return X[i]; }

  inline Elem_t& operator()(unsigned int i) { return X[i]; }

  inline Elem_t operator()(unsigned int i) const { return X[i]; }

  inline Elem_t operator()(unsigned int i, unsigned int j) const { return X[i * D + j]; }

  inline Elem_t& operator()(unsigned int i, unsigned int j) { return X[i * D + j]; }

  inline Elem_t* data() { return X; }

  inline const Elem_t* data() const { return X; }

  inline Elem_t* begin() { return X; }

  inline const Elem_t* begin() const { return X; }

  inline Elem_t* end() { return X + NumStored; }

  inline const Elem_t* end() const { return X + NumStored; }







private:
  T X[NumStored];
};



template<class T, unsigned D>
inline T diagonal_sum(const FullTensor<T, D>& rhs)
{
  T result = 0.0;
  for (int i = 0; i < D; i++)
    result += rhs(i, i);
  return result;
}

template<class T, unsigned D>
inline FullTensor<T, D> swapped_axes(const FullTensor<T, D>& rhs)
{
  FullTensor<T, D> result;
  for (int j = 0; j < D; j++)
    for (int i = 0; i < D; i++)
      result(i, j) = rhs(j, i);
  return result;
}

template<class T1, class T2, unsigned D>
inline T1 diagonal_sum(const FullTensor<T1, D>& a, const FullTensor<T2, D>& b)
{
  T1 result = 0.0;
  for (int i = 0; i < D; i++)
    for (int j = 0; j < D; j++)
      result += a(i, j) * b(j, i);
  return result;
}

template<class T, unsigned D>
inline T frobeniusInner(const FullTensor<T, D>& a, const FullTensor<T, D>& b)
{
  T result = 0.0;
  for (int i = 0; i < D * D; i++)
    result += a(i) * b(i);
  return result;
}

template<class T1, class T2, unsigned D>
inline typename BinaryResult<T1, T2, ActProduct>::Elem_t frobeniusInner(const FullTensor<T1, D>& a, const FullTensor<T2, D>& b)
{
  using T  = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  T result = 0.0;
  for (int i = 0; i < D * D; i++)
    result += a(i) * b(i);
  return result;
}


CORE_META_BINARY_OPERATORS(FullTensor, operator+, ActSum)
CORE_META_BINARY_OPERATORS(FullTensor, operator-, ActDifference)
CORE_META_BINARY_OPERATORS(FullTensor, operator*, ActProduct)
CORE_META_BINARY_OPERATORS(FullTensor, operator/, ActRatio)

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FullTensor<T1, D>& lhs,
                                                                        const FullTensor<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, FullTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FixedVector<T1, D>& lhs,
                                                                            const FullTensor<T2, D>& rhs)
{
  return DotDispatch<FixedVector<T1, D>, FullTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FullTensor<T1, D>& lhs,
                                                                            const FixedVector<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, FixedVector<T2, D>>::apply(lhs, rhs);
}







template<class T, unsigned D>
std::ostream& operator<<(std::ostream& out, const FullTensor<T, D>& rhs)
{
  if (D >= 1)
  {
    for (int i = 0; i < D; i++)
    {
      for (int j = 0; j < D - 1; j++)
      {
        out << rhs(i, j) << "  ";
      }
      out << rhs(i, D - 1) << " ";
      if (i < D - 1)
        out << std::endl;
    }
  }
  else
  {
    out << " " << rhs(0, 0) << " ";
  }
  return out;
}

template<class T, unsigned D>
std::istream& operator>>(std::istream& is, FullTensor<T, D>& rhs)
{
  for (int i = 0; i < D * D; i++)
    is >> rhs[i];
  return is;
}

template<class T, unsigned D>
bool operator==(const FullTensor<T, D>& lhs, const FullTensor<T, D>& rhs)
{
  for (int i = 0; i < D * D; i++)
    if (lhs[i] != rhs[i])
      return false;
  return true;
}

template<class T, unsigned D>
bool operator!=(const FullTensor<T, D>& lhs, const FullTensor<T, D>& rhs)
{
  return !(lhs == rhs);
}

}
#include "CoreContainers/SymmetricTensor.h"
#include "CoreContainers/SkewTensor.h"

namespace simlib
{
template<class T, unsigned D>
FullTensor<T, D>::FullTensor(const SymmetricTensor<T, D>& rhs)
{
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j)
      (*this)(i, j) = rhs(i, j);
}

template<class T, unsigned D>
FullTensor<T, D>::FullTensor(const SkewTensor<T, D>& rhs)
{
  for (int i = 0; i < D; ++i)
    for (int j = 0; j < D; ++j)
      (*this)(i, j) = rhs(i, j);
}

}

#endif
