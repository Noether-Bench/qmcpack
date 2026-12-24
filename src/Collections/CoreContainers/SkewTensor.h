

#ifndef SKEW_TENSOR_H
#define SKEW_TENSOR_H



#include "ExprTree/ExprTree.h"
#include "CoreContainers/CoreFixedMeta.h"
#include "CoreContainers/FullTensor.h"

#include <iostream>

namespace simlib
{


template<class T, unsigned D>
class SkewTensor
{
public:
  using Elem_t = T;
  enum
  {
    IndexRank = 2
  };
  enum
  {
    NumStored = D * (D - 1) / 2
  };

  SkewTensor() { AssignDispatch<SkewTensor<T, D>, T, ActStore>::apply(*this, T(0), ActStore()); }

  class SkipInitTag
  {};
  SkewTensor(SkipInitTag) {}

  SkewTensor(const T& x00) { AssignDispatch<SkewTensor<T, D>, T, ActStore>::apply(*this, x00, ActStore()); }
  SkewTensor(const T& x10, const T& x20, const T& x21)
  {
    X[0] = x10;
    X[1] = x20;
    X[2] = x21;
  }

  SkewTensor(const SkewTensor<T, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T, D>, ActStore>::apply(*this, rhs, ActStore());
  }

  SkewTensor(const FullTensor<T, D>& t)
  {
    for (int i = 1; i < D; ++i)
    {
      for (int j = 0; j < i; ++j)
        (*this)[((i - 1) * i / 2) + j] = (t(i, j) - t(j, i)) * 0.5;
    }
  }

  ~SkewTensor(){};

  SkewTensor<T, D>& operator=(const SkewTensor<T, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T, D>, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }
  template<class T1>
  SkewTensor<T, D>& operator=(const SkewTensor<T1, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T1, D>, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }
  SkewTensor<T, D>& operator=(const T& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, T, ActStore>::apply(*this, rhs, ActStore());
    return *this;
  }
  int get_num_stored(void) const { return NumStored; }
  template<class T1>
  SkewTensor<T, D>& operator+=(const SkewTensor<T1, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T1, D>, ActSumInto>::apply(*this, rhs, ActSumInto());
    return *this;
  }
  template<class T1>
  SkewTensor<T, D>& operator-=(const SkewTensor<T1, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T1, D>, ActDifferenceInto>::apply(*this, rhs, ActDifferenceInto());
    return *this;
  }
  template<class T1>
  SkewTensor<T, D>& operator*=(const SkewTensor<T1, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T1, D>, ActProductInto>::apply(*this, rhs, ActProductInto());
    return *this;
  }
  SkewTensor<T, D>& operator*=(const T& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, T, ActProductInto>::apply(*this, rhs, ActProductInto());
    return *this;
  }
  template<class T1>
  SkewTensor<T, D>& operator/=(const SkewTensor<T1, D>& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, SkewTensor<T1, D>, ActRatioInto>::apply(*this, rhs, ActRatioInto());
    return *this;
  }
  SkewTensor<T, D>& operator/=(const T& rhs)
  {
    AssignDispatch<SkewTensor<T, D>, T, ActRatioInto>::apply(*this, rhs, ActRatioInto());
    return *this;
  }
  int len(void) const { return NumStored; }
  int size(void) const { return sizeof(*this); }

  class SignedElemRef
  {
  public:
    SignedElemRef(Elem_t& elem, int mirror_sign) : stored_element(elem), mirror_sign_(mirror_sign) {}
    SignedElemRef(const SignedElemRef& src_copy) : stored_element(src_copy.stored_element), mirror_sign_(mirror_sign_) {}
    SignedElemRef& operator=(const SignedElemRef& a)
    {
      DebugCheck(mirror_sign_ != 0 || a.stored_element == -a.stored_element);
      stored_element = mirror_sign_ < 0 ? -a.stored_element : a.stored_element;
      return *this;
    }
    SignedElemRef& operator=(const Elem_t& e)
    {
      DebugCheck(mirror_sign_ != 0 || e == -e);
      stored_element = mirror_sign_ < 0 ? -e : e;
      return *this;
    }

    operator Elem_t() const { return (mirror_sign_ < 0 ? -stored_element : stored_element); }

  private:
    Elem_t& stored_element;
    int mirror_sign_;
  };


  Elem_t operator()(unsigned int i, unsigned int j) const
  {
    if (i == j)
      return T(0.0);
    else if (i < j)
      return -X[((j - 1) * j / 2) + i];
    else
      return X[((i - 1) * i / 2) + j];
  }


  SignedElemRef operator()(unsigned int i, unsigned int j)
  {
    if (i == j)
      return SignedElemRef(SkewTensor<T, D>::NullValue, 0);
    else
    {
      int lo = i < j ? i : j;
      int hi = i > j ? i : j;
      return SignedElemRef(X[((hi - 1) * hi / 2) + lo], i - j);
    }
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
  friend class SignedElemRef;

  T X[NumStored];

  static T NullValue;
};



template<class T>
class SkewTensor<T, 1>
{
public:
  using Elem_t = T;
  enum
  {
    IndexRank = 2
  };

  SkewTensor() {}

  SkewTensor(const SkewTensor<T, 1>&) {}

  ~SkewTensor() {}

  SkewTensor<T, 1>& operator=(const SkewTensor<T, 1>&) { return *this; }

  template<class T1>
  SkewTensor<T, 1>& operator=(const SkewTensor<T1, 1>&)
  {
    return *this;
  }

  SkewTensor<T, 1>& operator=(const T& rhs) { return *this; }

  int get_num_stored(void) const { return NumStored; }

  template<class T1>
  SkewTensor<T, 1>& operator+=(const SkewTensor<T1, 1>&)
  {
    return *this;
  }

  template<class T1>
  SkewTensor<T, 1>& operator-=(const SkewTensor<T1, 1>&)
  {
    return *this;
  }

  template<class T1>
  SkewTensor<T, 1>& operator*=(const SkewTensor<T1, 1>&)
  {
    return *this;
  }

  SkewTensor<T, 1>& operator*=(const T&) { return *this; }

  template<class T1>
  SkewTensor<T, 1>& operator/=(const SkewTensor<T1, 1>&)
  {
    return *this;
  }

  SkewTensor<T, 1>& operator/=(const T&) { return *this; }

  int len(void) const { return NumStored; }

  int size(void) const { return sizeof(*this); }

  class SignedElemRef
  {
  public:
    SignedElemRef(Elem_t& elem, int mirror_sign) : stored_element(elem), mirror_sign_(mirror_sign) {}
    SignedElemRef(const SignedElemRef& src_copy) : stored_element(src_copy.stored_element), mirror_sign_(mirror_sign_) {}
    SignedElemRef& operator=(const SignedElemRef& a)
    {
      DebugCheck(mirror_sign_ != 0 || a.stored_element == -a.stored_element);
      stored_element = mirror_sign_ < 0 ? -a.stored_element : a.stored_element;
      return *this;
    }
    SignedElemRef& operator=(const Elem_t& e)
    {
      DebugCheck(mirror_sign_ != 0 || e == -e);
      stored_element = mirror_sign_ < 0 ? -e : e;
      return *this;
    }

    operator Elem_t() const { return (mirror_sign_ < 0 ? -stored_element : stored_element); }

  private:
    Elem_t& stored_element;
    int mirror_sign_;
  };


  Elem_t operator()(unsigned int i, unsigned int j) const
  {
    DebugCheck(i == j);
    return T(0.0);
  }


  SignedElemRef operator()(unsigned int i, unsigned int j)
  {
    DebugCheck(i == j);
    return SignedElemRef(SkewTensor<T, 1>::NullValue, 0);
  }


  Elem_t operator[](unsigned int i) const
  {
    DebugCheck(i == 0);
    return SkewTensor<T, 1>::NullValue;
  }


  Elem_t operator()(unsigned int i) const
  {
    DebugCheck(i == 0);
    return SkewTensor<T, 1>::NullValue;
  }

  bool operator==(const SkewTensor<T, 1>& rhs_object) const { return true; }
  bool operator!=(const SkewTensor<T, 1>& rhs_object) const { return !(*this == rhs_object); }



private:
  friend class SignedElemRef;

  enum
  {
    NumStored = 0
  };

  static T NullValue;
};



template<class T, unsigned D>
T diagonal_sum(const SkewTensor<T, D>&)
{
  return T(0.0);
}

template<class T, unsigned D>
SkewTensor<T, D> swapped_axes(const SkewTensor<T, D>& rhs)
{
  return -rhs;
}


template<class T, unsigned D>
inline const SkewTensor<T, D>& operator+(const SkewTensor<T, D>& op)
{
  return op;
}



CORE_META_BINARY_OPERATORS(SkewTensor, operator+, ActSum)
CORE_META_BINARY_OPERATORS(SkewTensor, operator-, ActDifference)
CORE_META_BINARY_OPERATORS(SkewTensor, operator*, ActProduct)
CORE_META_BINARY_OPERATORS(SkewTensor, operator/, ActRatio)


template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SkewTensor<T1, D>& lhs,
                                                                        const SkewTensor<T2, D>& rhs)
{
  return DotDispatch<SkewTensor<T1, D>, SkewTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SkewTensor<T1, D>& lhs,
                                                                        const FullTensor<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, FullTensor<T2, D>>::apply(FullTensor<T1, D>(lhs), rhs);
}

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FullTensor<T1, D>& lhs,
                                                                        const SkewTensor<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, FullTensor<T2, D>>::apply(lhs, FullTensor<T2, D>(rhs));
}

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SkewTensor<T1, D>& lhs,
                                                                        const SymmetricTensor<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, FullTensor<T2, D>>::apply(FullTensor<T1, D>(lhs), FullTensor<T2, D>(rhs));
}

template<class T1, class T2, unsigned D>
inline FullTensor<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SymmetricTensor<T1, D>& lhs,
                                                                        const SkewTensor<T2, D>& rhs)
{
  return DotDispatch<FullTensor<T1, D>, FullTensor<T2, D>>::apply(FullTensor<T1, D>(lhs), FullTensor<T2, D>(rhs));
}

template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const FixedVector<T1, D>& lhs,
                                                                            const SkewTensor<T2, D>& rhs)
{
  return DotDispatch<FixedVector<T1, D>, SkewTensor<T2, D>>::apply(lhs, rhs);
}

template<class T1, class T2, unsigned D>
inline FixedVector<typename BinaryResult<T1, T2, ActProduct>::Elem_t, D> dot(const SkewTensor<T1, D>& lhs,
                                                                            const FixedVector<T2, D>& rhs)
{
  return DotDispatch<SkewTensor<T1, D>, FixedVector<T2, D>>::apply(lhs, rhs);
}







template<class T, unsigned D>
std::ostream& operator<<(std::ostream& out, const SkewTensor<T, D>& rhs)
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


template<class T, unsigned int D>
T SkewTensor<T, D>::NullValue = 0;

}
#endif
