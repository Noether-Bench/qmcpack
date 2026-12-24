

#ifndef SYMMETRIC_TENSOR_H
#define SYMMETRIC_TENSOR_H


#include "ExprTree/ExprTree.h"
#include "CoreContainers/CoreFixedMeta.h"
#include "CoreContainers/FullTensor.h"

#include <iostream>

namespace simlib
{


template<class T, unsigned D>
class SymmetricTensor
{
public:
  using Elem_t = T;
  enum
  {
    IndexRank = 2
  };
  enum
  {
    NumStored = D * (D + 1) / 2
  };

  template<class Rhs, class Op>
  using Assigner = AssignDispatch<SymmetricTensor<T, D>, Rhs, Op>;

  SymmetricTensor() { Assigner<T, ActStore>::apply(*this, T(0), ActStore()); }

  class SkipInitTag
  {};
  SymmetricTensor(SkipInitTag) {}

  SymmetricTensor(const T& x00) { Assigner<T, ActStore>::apply(*this, x00, ActStore()); }

  SymmetricTensor(const T& x00, const T& x10, const T& x11)
  {
    X[0] = x00;
    X[1] = x10;
    X[2] = x11;
  }
  SymmetricTensor(const T& x00, const T& x10, const T& x11, const T& x20, const T& x21, const T& x22)
  {
    X[0] = x00;
    X[1] = x10;
    X[2] = x11;
    X[3] = x20;
    X[4] = x21;
    X[5] = x22;
  }

  template<typename T1>
  SymmetricTensor(const SymmetricTensor<T1, D>& rhs)
  {
    Assigner<SymmetricTensor<T1, D>, ActStore>::apply(*this, rhs, ActStore());
  }

  SymmetricTensor(const FullTensor<T, D>& t)
  {
    for (int i = 0; i < D; ++i)
    {
      (*this)(i, i) = t(i, i);
      for (int j = i + 1; j < D; ++j)
        (*this)(i, j) = (t(i, j) + t(j, i)) * 0.5;
    }
  }

  ~SymmetricTensor(){};

  SymmetricTensor<T, D>& operator=(const SymmetricTensor<T, D>& rhs)
  {
    Assigner<SymmetricTensor<T, D>, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }
  template<class T1>
  SymmetricTensor<T, D>& operator=(const SymmetricTensor<T1, D>& rhs)
  {
    Assigner<SymmetricTensor<T1, D>, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }
  SymmetricTensor<T, D>& operator=(const T& rhs)
  {
    Assigner<T, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }
  SymmetricTensor<T, D>& operator=(const FullTensor<T, D>& rhs)
  {
    for (int i = 0; i < D; ++i)
    {
      (*this)(i, i) = rhs(i, i);
      for (int j = i + 1; j < D; ++j)
        (*this)(i, j) = (rhs(i, j) + rhs(j, i)) * 0.5;
    }
    return *this;
  }
  void setDiagonal(const T& rhs)
  {
    for (int i = 0; i < D; i++)
    {
      X[((i + 1) * i / 2) + i] = rhs;
    }
  }
  int get_num_stored(void) const { return NumStored; }
  template<class T1>
  SymmetricTensor<T, D>& operator+=(const SymmetricTensor<T1, D>& rhs)
  {
    Assigner<SymmetricTensor<T1, D>, ActSumInto>::apply(*this, rhs, ActSumInto());
    return *this;
  }
  SymmetricTensor<T, D>& operator+=(const T& rhs)
  {
    Assigner<T, ActSumInto>::apply(*this, rhs, ActSumInto());
    return *this;
  }
  template<class T1>
  SymmetricTensor<T, D>& operator-=(const SymmetricTensor<T1, D>& rhs)
  {
    Assigner<SymmetricTensor<T1, D>, ActDifferenceInto>::apply(*this, rhs, ActDifferenceInto());
    return *this;
  }
  SymmetricTensor<T, D>& operator-=(const T& rhs)
  {
    Assigner<T, ActDifferenceInto>::apply(*this, rhs, ActDifferenceInto());
    return *this;
  }
  template<class T1>
  SymmetricTensor<T, D>& operator*=(const SymmetricTensor<T1, D>& rhs)
  {
    Assigner<SymmetricTensor<T1, D>, ActProductInto>::apply(*this, rhs, ActProductInto());
    return *this;
  }
  SymmetricTensor<T, D>& operator*=(const T& rhs)
  {
    Assigner<T, ActProductInto>::apply(*this, rhs, ActProductInto());
    return *this;
  }
  template<class T1>
  SymmetricTensor<T, D>& operator/=(const SymmetricTensor<T1, D>& rhs)
  {
    Assigner<SymmetricTensor<T1, D>, ActRatioInto>::apply(*this, rhs, ActRatioInto());
    return *this;
  }
  SymmetricTensor<T, D>& operator/=(const T& rhs)
  {
    Assigner<T, ActRatioInto>::apply(*this, rhs, ActRatioInto());
    return *this;
  }
  int len(void) const { return NumStored; }
  int size(void) const { return sizeof(*this); }
  Elem_t operator()(unsigned int i, unsigned int j) const
  {
    int lo = i < j ? i : j;
    int hi = i > j ? i : j;
    return X[((hi + 1) * hi / 2) + lo];
  }
  Elem_t& operator()(unsigned int i, unsigned int j)
  {
    int lo = i < j ? i : j;
    int hi = i > j ? i : j;
    return X[((hi + 1) * hi / 2) + lo];
  }
  Elem_t HL(unsigned int hi, unsigned int lo) const
  {
    DebugCheck(hi >= lo);
    DebugCheck(hi < D);
    DebugCheck(lo < D);
    return X[hi * (hi + 1) / 2 + lo];
  }
  Elem_t& HL(unsigned int hi, unsigned int lo)
  {
    DebugCheck(hi >= lo);
    DebugCheck(hi < D);
    DebugCheck(lo < D);
    return X[hi * (hi + 1) / 2 + lo];
  }
  Elem_t& operator[](unsigned int i)
  {
    DebugCheck(i < NumStored);
    return X[i];
  }
  Elem_t operator[](unsigned int i) const
  {
    DebugCheck(i < NumStored);
    return X[i];
  }
  Elem_t& operator()(unsigned int i)
  {
    DebugCheck(i < NumStored);
    return X[i];
  }
  Elem_t operator()(unsigned int i) const
  {
    DebugCheck(i < NumStored);
    return X[i];
  }




private:
  T X[NumStored];
};



template<class T, unsigned D>
T diagonal_sum(const SymmetricTensor<T, D>& rhs)
{
  T result = 0.0;
  for (int i = 0; i < D; i++)
    result += rhs(i, i);
  return result;
}

template<class T, unsigned D>
SymmetricTensor<T, D> swapped_axes(const SymmetricTensor<T, D>& rhs)
{
  return rhs;
}






CORE_META_BINARY_OPERATORS(SymmetricTensor, operator+, ActSum)
CORE_META_BINARY_OPERATORS(SymmetricTensor, operator-, ActDifference)
CORE_META_BINARY_OPERATORS(SymmetricTensor, operator*, ActProduct)
CORE_META_BINARY_OPERATORS(SymmetricTensor, operator/, ActRatio)



template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SymmetricTensor<T1, D>& lhs,
                                                                        const SymmetricTensor<T2, D>& rhs)
{
  return DotDispatch<SymmetricTensor<T1, D>, SymmetricTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SymmetricTensor<T1, D>& lhs,
                                                                        const FullTensor<T2, D>& rhs)
{
  return DotDispatch<SymmetricTensor<T1, D>, FullTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FullTensor<T1, D>& lhs,
                                                                        const SymmetricTensor<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, SymmetricTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FixedVector<T1, D>& lhs,
                                                                            const SymmetricTensor<T2, D>& rhs)
{
  return DotDispatch<FixedVector<T1, D>, SymmetricTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SymmetricTensor<T1, D>& lhs,
                                                                            const FixedVector<T2, D>& rhs)
{
  return DotDispatch<SymmetricTensor<T1, D>, FixedVector<T2, D>>::apply(lhs, rhs);
}


template<class T, unsigned D>
std::ostream& operator<<(std::ostream& out, const SymmetricTensor<T, D>& rhs)
{
  if (D >= 1)
  {
    for (int i = 0; i < D; i++)
    {
      for (int j = 0; j < D - 1; j++)
      {
        out << rhs(i, j) << " ";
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

}
#endif
