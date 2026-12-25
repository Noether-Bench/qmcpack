

#ifndef CORE_FIXEDVECTOR_OPERATORS_H
#define CORE_FIXEDVECTOR_OPERATORS_H
#include <complex>

namespace simlib
{
template<class T1>
struct BinaryResult<T1, std::complex<T1>, ActProduct>
{
  using Elem_t = std::complex<T1>;
};

template<class T1>
struct BinaryResult<std::complex<T1>, T1, ActProduct>
{
  using Elem_t = std::complex<T1>;
};


template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<FixedVector<T1, D>, FixedVector<T2, D>, OP>
{
  inline static void apply(FixedVector<T1, D>& lhs, const FixedVector<T2, D>& rhs, OP op)
  {
    for (unsigned d = 0; d < D; ++d)
      op(lhs[d], rhs[d]);
  }
};

template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<FixedVector<T1, D>, T2, OP>
{
  inline static void apply(FixedVector<T1, D>& lhs, const T2& rhs, OP op)
  {
    for (unsigned d = 0; d < D; ++d)
      op(lhs[d], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 1>, FixedVector<T2, 1>, OP>
{
  inline static void apply(FixedVector<T1, 1>& lhs, const FixedVector<T2, 1>& rhs, OP op) { op(lhs[0], rhs[0]); }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 1>, T2, OP>
{
  inline static void apply(FixedVector<T1, 1>& lhs, const T2& rhs, OP op) { op(lhs[0], rhs); }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 2>, FixedVector<T2, 2>, OP>
{
  inline static void apply(FixedVector<T1, 2>& lhs, const FixedVector<T2, 2>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 2>, T2, OP>
{
  inline static void apply(FixedVector<T1, 2>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 3>, FixedVector<T2, 3>, OP>
{
  inline static void apply(FixedVector<T1, 3>& lhs, const FixedVector<T2, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 3>, FixedVector<std::complex<T2>, 3>, OP>
{
  inline static void apply(FixedVector<T1, 3>& lhs, const FixedVector<std::complex<T2>, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0].real());
    op(lhs[1], rhs[1].real());
    op(lhs[2], rhs[2].real());
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<std::complex<T1>, 3>, FixedVector<std::complex<T2>, 3>, OP>
{
  inline static void apply(FixedVector<std::complex<T1>, 3>& lhs, const FixedVector<std::complex<T2>, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedVector<T1, 3>, T2, OP>
{
  inline static void apply(FixedVector<T1, 3>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
  }
};



template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<FixedVector<T1, D>, FixedVector<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FixedVector<T1, D>& lhs, const FixedVector<T2, D>& rhs, OP op)
  {
    FixedVector<Elem_t, D> ret;
    for (unsigned d = 0; d < D; ++d)
      ret[d] = op(lhs[d], rhs[d]);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<FixedVector<T1, D>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FixedVector<T1, D>& lhs, const T2& rhs, OP op)
  {
    FixedVector<Elem_t, D> ret;
    for (unsigned d = 0; d < D; ++d)
      ret[d] = op(lhs[d], rhs);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<T1, FixedVector<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const T1& lhs, const FixedVector<T2, D>& rhs, OP op)
  {
    FixedVector<Elem_t, D> ret;
    for (unsigned d = 0; d < D; ++d)
      ret[d] = op(lhs, rhs[d]);
    return ret;
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FixedVector<T1, 1>, FixedVector<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const FixedVector<T1, 1>& lhs, const FixedVector<T2, 1>& rhs, OP op)
  {
    return FixedVector<Elem_t, 1>(op(lhs[0], rhs[0]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedVector<T1, 1>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const FixedVector<T1, 1>& lhs, const T2& rhs, OP op)
  {
    return FixedVector<Elem_t, 1>(op(lhs[0], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedVector<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 1> apply(const T1& lhs, const FixedVector<T2, 1>& rhs, OP op)
  {
    return FixedVector<Elem_t, 1>(op(lhs, rhs[0]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FixedVector<T1, 2>, FixedVector<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const FixedVector<T1, 2>& lhs, const FixedVector<T2, 2>& rhs, OP op)
  {
    return FixedVector<Elem_t, 2>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedVector<T1, 2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const FixedVector<T1, 2>& lhs, const T2& rhs, OP op)
  {
    return FixedVector<Elem_t, 2>(op(lhs[0], rhs), op(lhs[1], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedVector<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 2> apply(const T1& lhs, const FixedVector<T2, 2>& rhs, OP op)
  {
    return FixedVector<Elem_t, 2>(op(lhs, rhs[0]), op(lhs, rhs[1]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FixedVector<T1, 3>, FixedVector<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FixedVector<T1, 3>& lhs, const FixedVector<T2, 3>& rhs, OP op)
  {
    return FixedVector<Elem_t, 3>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedVector<T1, 3>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FixedVector<T1, 3>& lhs, const T2& rhs, OP op)
  {
    return FixedVector<Elem_t, 3>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedVector<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const T1& lhs, const FixedVector<T2, 3>& rhs, OP op)
  {
    return FixedVector<Elem_t, 3>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]));
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<FixedVector<T1, D>, FixedVector<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<T1, D>& lhs, const FixedVector<T2, D>& rhs)
  {
    Elem_t res = lhs[0] * rhs[0];
    for (unsigned d = 1; d < D; ++d)
      res += lhs[d] * rhs[d];
    return res;
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 1>, FixedVector<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<T1, 1>& lhs, const FixedVector<T2, 1>& rhs) { return lhs[0] * rhs[0]; }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 2>, FixedVector<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<T1, 2>& lhs, const FixedVector<T2, 2>& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1];
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 3>, FixedVector<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<T1, 3>& lhs, const FixedVector<T2, 3>& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 4>, FixedVector<T2, 4>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<T1, 4>& lhs, const FixedVector<T2, 4>& rhs)
  {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2] + lhs[3] * rhs[3];
  }
};

template<class T1>
struct DotDispatch<FixedVector<T1, 3>, FixedVector<std::complex<T1>, 3>>
{
  using Elem_t = T1;
  inline static Elem_t apply(const FixedVector<T1, 3>& lhs, const FixedVector<std::complex<T1>, 3>& rhs)
  {
    return lhs[0] * rhs[0].real() + lhs[1] * rhs[1].real() + lhs[2] * rhs[2].real();
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<std::complex<T1>, 3>, FixedVector<T2, 3>>
{
  using Elem_t = T1;
  inline static Elem_t apply(const FixedVector<std::complex<T1>, 3>& lhs, const FixedVector<T2, 3>& rhs)
  {
    return lhs[0].real() * rhs[0] + lhs[1].real() * rhs[1] + lhs[2].real() * rhs[2];
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<std::complex<T1>, 3>, FixedVector<std::complex<T2>, 3>>
{
  using Elem_t = typename BinaryResult<std::complex<T1>, std::complex<T2>, ActProduct>::Elem_t;
  inline static Elem_t apply(const FixedVector<std::complex<T1>, 3>& lhs, const FixedVector<std::complex<T2>, 3>& rhs)
  {
    return std::complex<T1>(lhs[0].real() * rhs[0].real() - lhs[0].imag() * rhs[0].imag() +
                                lhs[1].real() * rhs[1].real() - lhs[1].imag() * rhs[1].imag() +
                                lhs[2].real() * rhs[2].real() - lhs[2].imag() * rhs[2].imag(),
                            lhs[0].real() * rhs[0].imag() + lhs[0].imag() * rhs[0].real() +
                                lhs[1].real() * rhs[1].imag() + lhs[1].imag() * rhs[1].real() +
                                lhs[2].real() * rhs[2].imag() + lhs[2].imag() * rhs[2].real());
  }
};


template<class T1, class T2>
struct VecProdDispatch
{};


template<class T1, class T2, unsigned D>
struct VecProdDispatch<FixedVector<T1, D>, FixedVector<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, D> apply(const FixedVector<T1, D>& a, const FixedVector<T2, D>& b)
  {
    FixedVector<Elem_t, D> sentinelVec(-99999);
    return sentinelVec;
  }
};

template<class T1, class T2>
struct VecProdDispatch<FixedVector<T1, 3>, FixedVector<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FixedVector<Elem_t, 3> apply(const FixedVector<T1, 3>& a, const FixedVector<T2, 3>& b)
  {
    FixedVector<Elem_t, 3> vectorProduct;
    vectorProduct[0] = a[1] * b[2] - a[2] * b[1];
    vectorProduct[1] = a[2] * b[0] - a[0] * b[2];
    vectorProduct[2] = a[0] * b[1] - a[1] * b[0];
    return vectorProduct;
  }
};

}

#endif
