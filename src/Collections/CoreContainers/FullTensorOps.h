

#ifndef CORE_FULLTENSOR_OPERATORS_H
#define CORE_FULLTENSOR_OPERATORS_H

namespace simlib
{
template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<FullTensor<T1, D>, FullTensor<T2, D>, OP>
{
  inline static void apply(FullTensor<T1, D>& lhs, const FullTensor<T2, D>& rhs, OP op)
  {
    for (unsigned d = 0; d < D * D; ++d)
      op(lhs[d], rhs[d]);
  }
};

template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<FullTensor<T1, D>, T2, OP>
{
  inline static void apply(FullTensor<T1, D>& lhs, T2 rhs, OP op)
  {
    for (unsigned d = 0; d < D * D; ++d)
      op(lhs[d], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FullTensor<T1, 1>, FullTensor<T2, 1>, OP>
{
  inline static void apply(FullTensor<T1, 1>& lhs, const FullTensor<T2, 1>& rhs, OP op) { op(lhs[0], rhs[0]); }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FullTensor<T1, 1>, T2, OP>
{
  inline static void apply(FullTensor<T1, 1>& lhs, T2 rhs, OP op) { op(lhs[0], rhs); }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FullTensor<T1, 2>, FullTensor<T2, 2>, OP>
{
  inline static void apply(FullTensor<T1, 2>& lhs, const FullTensor<T2, 2>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
    op(lhs[3], rhs[3]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FullTensor<T1, 2>, T2, OP>
{
  inline static void apply(FullTensor<T1, 2>& lhs, T2 rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
    op(lhs[3], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FullTensor<T1, 3>, FullTensor<T2, 3>, OP>
{
  inline static void apply(FullTensor<T1, 3>& lhs, const FullTensor<T2, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
    op(lhs[3], rhs[3]);
    op(lhs[4], rhs[4]);
    op(lhs[5], rhs[5]);
    op(lhs[6], rhs[6]);
    op(lhs[7], rhs[7]);
    op(lhs[8], rhs[8]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FullTensor<T1, 3>, T2, OP>
{
  inline static void apply(FullTensor<T1, 3>& lhs, T2 rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
    op(lhs[3], rhs);
    op(lhs[4], rhs);
    op(lhs[5], rhs);
    op(lhs[6], rhs);
    op(lhs[7], rhs);
    op(lhs[8], rhs);
  }
};



template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<SymmetricTensor<T1, D>, SymmetricTensor<T2, D>, OP>
{
  inline static void apply(SymmetricTensor<T1, D>& lhs, const SymmetricTensor<T2, D>& rhs, OP op)
  {
    for (unsigned d = 0; d < D * (D + 1) / 2; ++d)
      op(lhs[d], rhs[d]);
  }
};

template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<SymmetricTensor<T1, D>, T2, OP>
{
  inline static void apply(SymmetricTensor<T1, D>& lhs, T2 rhs, OP op)
  {
    for (unsigned d = 0; d < D * (D + 1) / 2; ++d)
      op(lhs[d], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<SymmetricTensor<T1, 1>, SymmetricTensor<T2, 1>, OP>
{
  inline static void apply(SymmetricTensor<T1, 1>& lhs, const SymmetricTensor<T2, 1>& rhs, OP op) { op(lhs[0], rhs[0]); }
};

template<class T1, class T2, class OP>
struct AssignDispatch<SymmetricTensor<T1, 1>, T2, OP>
{
  inline static void apply(SymmetricTensor<T1, 1>& lhs, T2 rhs, OP op) { op(lhs[0], rhs); }
};


template<class T1, class T2, class OP>
struct AssignDispatch<SymmetricTensor<T1, 2>, SymmetricTensor<T2, 2>, OP>
{
  inline static void apply(SymmetricTensor<T1, 2>& lhs, const SymmetricTensor<T2, 2>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<SymmetricTensor<T1, 2>, T2, OP>
{
  inline static void apply(SymmetricTensor<T1, 2>& lhs, T2 rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<SymmetricTensor<T1, 3>, SymmetricTensor<T2, 3>, OP>
{
  inline static void apply(SymmetricTensor<T1, 3>& lhs, const SymmetricTensor<T2, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
    op(lhs[3], rhs[3]);
    op(lhs[4], rhs[4]);
    op(lhs[5], rhs[5]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<SymmetricTensor<T1, 3>, T2, OP>
{
  inline static void apply(SymmetricTensor<T1, 3>& lhs, T2 rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
    op(lhs[3], rhs);
    op(lhs[4], rhs);
    op(lhs[5], rhs);
  }
};


template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<SkewTensor<T1, D>, SkewTensor<T2, D>, OP>
{
  inline static void apply(SkewTensor<T1, D>& lhs, const SkewTensor<T2, D>& rhs, OP op)
  {
    for (unsigned d = 0; d < D * (D - 1) / 2; ++d)
      op(lhs[d], rhs[d]);
  }
};

template<class T1, class T2, class OP, unsigned D>
struct AssignDispatch<SkewTensor<T1, D>, T2, OP>
{
  inline static void apply(SkewTensor<T1, D>& lhs, T2 rhs, OP op)
  {
    for (unsigned d = 0; d < D * (D - 1) / 2; ++d)
      op(lhs[d], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<SkewTensor<T1, 1>, SkewTensor<T2, 1>, OP>
{
  inline static void apply(SkewTensor<T1, 1>& lhs, const SkewTensor<T2, 1>& rhs, OP op) {}
};

template<class T1, class T2, class OP>
struct AssignDispatch<SkewTensor<T1, 1>, T2, OP>
{
  inline static void apply(SkewTensor<T1, 1>& lhs, T2 rhs, OP op) {}
};


template<class T1, class T2, class OP>
struct AssignDispatch<SkewTensor<T1, 2>, SkewTensor<T2, 2>, OP>
{
  inline static void apply(SkewTensor<T1, 2>& lhs, const SkewTensor<T2, 2>& rhs, OP op) { op(lhs[0], rhs[0]); }
};

template<class T1, class T2, class OP>
struct AssignDispatch<SkewTensor<T1, 2>, T2, OP>
{
  inline static void apply(SkewTensor<T1, 2>& lhs, T2 rhs, OP op) { op(lhs[0], rhs); }
};


template<class T1, class T2, class OP>
struct AssignDispatch<SkewTensor<T1, 3>, SkewTensor<T2, 3>, OP>
{
  inline static void apply(SkewTensor<T1, 3>& lhs, const SkewTensor<T2, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<SkewTensor<T1, 3>, T2, OP>
{
  inline static void apply(SkewTensor<T1, 3>& lhs, T2 rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
  }
};


template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<FullTensor<T1, D>, FullTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const FullTensor<T1, D>& lhs, const FullTensor<T2, D>& rhs, OP op)
  {
    FullTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * D; ++d)
      ret[d] = op(lhs[d], rhs[d]);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<FullTensor<T1, D>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const FullTensor<T1, D>& lhs, T2 rhs, OP op)
  {
    FullTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * D; ++d)
      ret[d] = op(lhs[d], rhs);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<T1, FullTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(T1 lhs, const FullTensor<T2, D>& rhs, OP op)
  {
    FullTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * D; ++d)
      ret[d] = op(lhs, rhs[d]);
    return ret;
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FullTensor<T1, 1>, FullTensor<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(const FullTensor<T1, 1>& lhs, const FullTensor<T2, 1>& rhs, OP op)
  {
    return FullTensor<Elem_t, 1>(op(lhs[0], rhs[0]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FullTensor<T1, 1>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(const FullTensor<T1, 1>& lhs, T2 rhs, OP op)
  {
    return FullTensor<Elem_t, 1>(op(lhs[0], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FullTensor<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(T1 lhs, const FullTensor<T2, 1>& rhs, OP op)
  {
    return FullTensor<Elem_t, 1>(op(lhs, rhs[0]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FullTensor<T1, 2>, FullTensor<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(const FullTensor<T1, 2>& lhs, const FullTensor<T2, 2>& rhs, OP op)
  {
    return FullTensor<Elem_t, 2>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]), op(lhs[3], rhs[3]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FullTensor<T1, 2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(const FullTensor<T1, 2>& lhs, T2 rhs, OP op)
  {
    return FullTensor<Elem_t, 2>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs), op(lhs[3], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FullTensor<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(T1 lhs, const FullTensor<T2, 2>& rhs, OP op)
  {
    return FullTensor<Elem_t, 2>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]), op(lhs, rhs[3]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FullTensor<T1, 3>, FullTensor<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(const FullTensor<T1, 3>& lhs, const FullTensor<T2, 3>& rhs, OP op)
  {
    return FullTensor<Elem_t, 3>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]), op(lhs[3], rhs[3]),
                             op(lhs[4], rhs[4]), op(lhs[5], rhs[5]), op(lhs[6], rhs[6]), op(lhs[7], rhs[7]),
                             op(lhs[8], rhs[8]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FullTensor<T1, 3>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(const FullTensor<T1, 3>& lhs, T2 rhs, OP op)
  {
    return FullTensor<Elem_t, 3>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs), op(lhs[3], rhs), op(lhs[4], rhs),
                             op(lhs[5], rhs), op(lhs[6], rhs), op(lhs[7], rhs), op(lhs[8], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FullTensor<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(T1 lhs, const FullTensor<T2, 3>& rhs, OP op)
  {
    return FullTensor<Elem_t, 3>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]), op(lhs, rhs[3]), op(lhs, rhs[4]),
                             op(lhs, rhs[5]), op(lhs, rhs[6]), op(lhs, rhs[7]), op(lhs, rhs[8]));
  }
};


template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<SymmetricTensor<T1, D>, SymmetricTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, D> apply(const SymmetricTensor<T1, D>& lhs, const SymmetricTensor<T2, D>& rhs, OP op)
  {
    SymmetricTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * (D + 1) / 2; ++d)
      ret[d] = op(lhs[d], rhs[d]);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<SymmetricTensor<T1, D>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, D> apply(const SymmetricTensor<T1, D>& lhs, T2 rhs, OP op)
  {
    SymmetricTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * (D + 1) / 2; ++d)
      ret[d] = op(lhs[d], rhs);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<T1, SymmetricTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, D> apply(T1 lhs, const SymmetricTensor<T2, D>& rhs, OP op)
  {
    SymmetricTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * (D + 1) / 2; ++d)
      ret[d] = op(lhs, rhs[d]);
    return ret;
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<SymmetricTensor<T1, 1>, SymmetricTensor<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 1> apply(const SymmetricTensor<T1, 1>& lhs, const SymmetricTensor<T2, 1>& rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 1>(op(lhs[0], rhs[0]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<SymmetricTensor<T1, 1>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 1> apply(const SymmetricTensor<T1, 1>& lhs, T2 rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 1>(op(lhs[0], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, SymmetricTensor<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 1> apply(T1 lhs, const SymmetricTensor<T2, 1>& rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 1>(op(lhs, rhs[0]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<SymmetricTensor<T1, 2>, SymmetricTensor<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 2> apply(const SymmetricTensor<T1, 2>& lhs, const SymmetricTensor<T2, 2>& rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 2>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<SymmetricTensor<T1, 2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 2> apply(const SymmetricTensor<T1, 2>& lhs, T2 rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 2>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, SymmetricTensor<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 2> apply(T1 lhs, const SymmetricTensor<T2, 2>& rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 2>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<SymmetricTensor<T1, 3>, SymmetricTensor<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 3> apply(const SymmetricTensor<T1, 3>& lhs, const SymmetricTensor<T2, 3>& rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 3>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]), op(lhs[3], rhs[3]),
                                op(lhs[4], rhs[4]), op(lhs[5], rhs[5]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<SymmetricTensor<T1, 3>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 3> apply(const SymmetricTensor<T1, 3>& lhs, T2 rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 3>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs), op(lhs[3], rhs), op(lhs[4], rhs),
                                op(lhs[5], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, SymmetricTensor<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SymmetricTensor<Elem_t, 3> apply(T1 lhs, const SymmetricTensor<T2, 3>& rhs, OP op)
  {
    return SymmetricTensor<Elem_t, 3>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]), op(lhs, rhs[3]), op(lhs, rhs[4]),
                                op(lhs, rhs[5]));
  }
};


template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<SymmetricTensor<T1, D>, FullTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const SymmetricTensor<T1, D>& lhs, const FullTensor<T2, D>& rhs, OP op)
  {
    FullTensor<Elem_t, D> ret;
    for (unsigned i = 0; i < D; i++)
      for (unsigned j = 0; j < D; j++)
        ret(i, j) = op(lhs(i, j), rhs(i, j));
    return ret;
  }
};


template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<FullTensor<T1, D>, SymmetricTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const FullTensor<T1, D>& lhs, const SymmetricTensor<T2, D>& rhs, OP op)
  {
    FullTensor<Elem_t, D> ret;
    for (unsigned i = 0; i < D; i++)
      for (unsigned j = 0; j < D; j++)
        ret(i, j) = op(lhs(i, j), rhs(i, j));
    return ret;
  }
};


template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<SkewTensor<T1, D>, SkewTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, D> apply(const SkewTensor<T1, D>& lhs, const SkewTensor<T2, D>& rhs, OP op)
  {
    SkewTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * (D - 1) / 2; ++d)
      ret[d] = op(lhs[d], rhs[d]);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<SkewTensor<T1, D>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, D> apply(const SkewTensor<T1, D>& lhs, T2 rhs, OP op)
  {
    SkewTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * (D - 1) / 2; ++d)
      ret[d] = op(lhs[d], rhs);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D>
struct BinaryDispatch<T1, SkewTensor<T2, D>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, D> apply(T1 lhs, const SkewTensor<T2, D>& rhs, OP op)
  {
    SkewTensor<Elem_t, D> ret;
    for (unsigned d = 0; d < D * (D - 1) / 2; ++d)
      ret[d] = op(lhs, rhs[d]);
    return ret;
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<SkewTensor<T1, 1>, SkewTensor<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 1> apply(const SkewTensor<T1, 1>& lhs, const SkewTensor<T2, 1>& rhs, OP op)
  {
    return SkewTensor<Elem_t, 1>(SkewTensor<Elem_t, 1>::SkipInitTag());
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<SkewTensor<T1, 1>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 1> apply(const SkewTensor<T1, 1>& lhs, T2 rhs, OP op)
  {
    return SkewTensor<Elem_t, 1>(SkewTensor<Elem_t, 1>::SkipInitTag());
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, SkewTensor<T2, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 1> apply(T1 lhs, const SkewTensor<T2, 1>& rhs, OP op)
  {
    return SkewTensor<Elem_t, 1>(SkewTensor<Elem_t, 1>::SkipInitTag());
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<SkewTensor<T1, 2>, SkewTensor<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 2> apply(const SkewTensor<T1, 2>& lhs, const SkewTensor<T2, 2>& rhs, OP op)
  {
    return SkewTensor<Elem_t, 2>(op(lhs[0], rhs[0]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<SkewTensor<T1, 2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 2> apply(const SkewTensor<T1, 2>& lhs, T2 rhs, OP op)
  {
    return SkewTensor<Elem_t, 2>(op(lhs[0], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, SkewTensor<T2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 2> apply(T1 lhs, const SkewTensor<T2, 2>& rhs, OP op)
  {
    return SkewTensor<Elem_t, 2>(op(lhs, rhs[0]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<SkewTensor<T1, 3>, SkewTensor<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 3> apply(const SkewTensor<T1, 3>& lhs, const SkewTensor<T2, 3>& rhs, OP op)
  {
    return SkewTensor<Elem_t, 3>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<SkewTensor<T1, 3>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 3> apply(const SkewTensor<T1, 3>& lhs, T2 rhs, OP op)
  {
    return SkewTensor<Elem_t, 3>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, SkewTensor<T2, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static SkewTensor<Elem_t, 3> apply(T1 lhs, const SkewTensor<T2, 3>& rhs, OP op)
  {
    return SkewTensor<Elem_t, 3>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]));
  }
};


template<class T, unsigned D>
inline typename FullTensor<T, D>::Elem_t det(const FullTensor<T, D>& a)
{
  return 0;
}

template<class T>
inline typename FullTensor<T, 1>::Elem_t det(const FullTensor<T, 1>& a)
{
  return a(0, 0);
}

template<class T>
inline typename FullTensor<T, 2>::Elem_t det(const FullTensor<T, 2>& a)
{
  return a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
}

template<class T>
inline typename FullTensor<T, 3>::Elem_t det(const FullTensor<T, 3>& a)
{
  return a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) + a(0, 1) * (a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2)) +
      a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
}

template<class T, unsigned D>
inline FullTensor<T, D> invert_tensor(const FullTensor<T, D>& a)
{
  return FullTensor<T, D>();
}

template<class T>
inline FullTensor<T, 1> invert_tensor(const FullTensor<T, 1>& a)
{
  return FullTensor<T, 1>(1.0 / a(0, 0));
}

template<class T>
inline FullTensor<T, 2> invert_tensor(const FullTensor<T, 2>& a)
{
  T inv_det = 1 / det(a);
  return FullTensor<T, 2>(inv_det * a(1, 1), -inv_det * a(0, 1), -inv_det * a(1, 0), inv_det * a(0, 0));
}

template<class T>
inline FullTensor<T, 3> invert_tensor(const FullTensor<T, 3>& a)
{
  T inv_det = 1 / det(a);
  return FullTensor<T, 3>(inv_det * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)), inv_det * (a(2, 1) * a(0, 2) - a(2, 2) * a(0, 1)),
                      inv_det * (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)), inv_det * (a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2)),
                      inv_det * (a(2, 2) * a(0, 0) - a(2, 0) * a(0, 2)), inv_det * (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)),
                      inv_det * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0)), inv_det * (a(2, 0) * a(0, 1) - a(2, 1) * a(0, 0)),
                      inv_det * (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)));
}


template<class T>
inline FullTensor<T, 3> lowerFactor(const FullTensor<T, 3>& a)
{
  FullTensor<T, 3> L;
  T pivot0Recip;
  L(0, 0) = sqrt(a(0, 0));
  pivot0Recip  = 1.0 / L(0, 0);
  L(1, 0) = a(1, 0) * pivot0Recip;
  L(2, 0) = a(2, 0) * pivot0Recip;
  L(1, 1) = sqrt(a(1, 1) - L(1, 0) * L(1, 0));
  L(2, 1) = (a(2, 1) - L(2, 0) * L(1, 0)) / L(1, 1);
  L(2, 2) = sqrt(a(2, 2) - (L(2, 0) * L(2, 0) + L(2, 1) * L(2, 1)));
  return L;
}


template<class T1, class T2, unsigned D>
struct DotDispatch<FullTensor<T1, D>, FullTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const FullTensor<T1, D>& lhs, const FullTensor<T2, D>& rhs)
  {
    FullTensor<Elem_t, D> res = FullTensor<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
      for (unsigned int j = 0; j < D; ++j)
      {
        Elem_t sum = lhs(i, 0) * rhs(0, j);
        for (unsigned int k = 1; k < D; ++k)
          sum += lhs(i, k) * rhs(k, j);
        res(i, j) = sum;
      }
    return res;
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 1>, FullTensor<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(const FullTensor<T1, 1>& lhs, const FullTensor<T2, 1>& rhs)
  {
    return FullTensor<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 2>, FullTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(const FullTensor<T1, 2>& lhs, const FullTensor<T2, 2>& rhs)
  {
    return FullTensor<Elem_t, 2>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<FullTensor<T1, 3>, FullTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(const FullTensor<T1, 3>& lhs, const FullTensor<T2, 3>& rhs)
  {
    return FullTensor<Elem_t, 3>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0) + lhs(0, 2) * rhs(2, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1) + lhs(0, 2) * rhs(2, 1),
                             lhs(0, 0) * rhs(0, 2) + lhs(0, 1) * rhs(1, 2) + lhs(0, 2) * rhs(2, 2),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0) + lhs(1, 2) * rhs(2, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1) + lhs(1, 2) * rhs(2, 1),
                             lhs(1, 0) * rhs(0, 2) + lhs(1, 1) * rhs(1, 2) + lhs(1, 2) * rhs(2, 2),
                             lhs(2, 0) * rhs(0, 0) + lhs(2, 1) * rhs(1, 0) + lhs(2, 2) * rhs(2, 0),
                             lhs(2, 0) * rhs(0, 1) + lhs(2, 1) * rhs(1, 1) + lhs(2, 2) * rhs(2, 1),
                             lhs(2, 0) * rhs(0, 2) + lhs(2, 1) * rhs(1, 2) + lhs(2, 2) * rhs(2, 2));
  }
};


template<class T1, class T2, unsigned D>
struct DotDispatch<SymmetricTensor<T1, D>, SymmetricTensor<T2, D>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, D> apply(const SymmetricTensor<T1, D>& lhs, const SymmetricTensor<T2, D>& rhs)
  {
    FullTensor<Elem_t, D> res = FullTensor<Elem_t, D>::SkipInitTag();
    for (unsigned int i = 0; i < D; ++i)
      for (unsigned int j = i; j < D; ++j)
      {
        Elem_t sum = lhs.HL(i, 0) * rhs.HL(j, 0);
        int k      = 1;
        for (; k < i; ++k)
          sum += lhs.HL(i, k) * rhs.HL(j, k);
        for (; k < j; ++k)
          sum += lhs.HL(k, i) * rhs.HL(j, k);
        for (; k < D; ++k)
          sum += lhs.HL(k, i) * rhs.HL(k, j);
        res(i, j) = sum;
      }
    return res;
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 1>, SymmetricTensor<T2, 1>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 1> apply(const SymmetricTensor<T1, 1>& lhs, const SymmetricTensor<T2, 1>& rhs)
  {
    return FullTensor<Elem_t, 1>(lhs[0] * rhs[0]);
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 2>, SymmetricTensor<T2, 2>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 2> apply(const SymmetricTensor<T1, 2>& lhs, const SymmetricTensor<T2, 2>& rhs)
  {
    return FullTensor<Elem_t, 2>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1));
  }
};

template<class T1, class T2>
struct DotDispatch<SymmetricTensor<T1, 3>, SymmetricTensor<T2, 3>>
{
  using Elem_t = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  inline static FullTensor<Elem_t, 3> apply(const SymmetricTensor<T1, 3>& lhs, const SymmetricTensor<T2, 3>& rhs)
  {
    return FullTensor<Elem_t, 3>(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0) + lhs(0, 2) * rhs(2, 0),
                             lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1) + lhs(0, 2) * rhs(2, 1),
                             lhs(0, 0) * rhs(0, 2) + lhs(0, 1) * rhs(1, 2) + lhs(0, 2) * rhs(2, 2),
                             lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0) + lhs(1, 2) * rhs(2, 0),
                             lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1) + lhs(1, 2) * rhs(2, 1),
                             lhs(1, 0) * rhs(0, 2) + lhs(1, 1) * rhs(1, 2) + lhs(1, 2) * rhs(2, 2),
                             lhs(2, 0) * rhs(0, 0) + lhs(2, 1) * rhs(1, 0) + lhs(2, 2) * rhs(2, 0),
                             lhs(2, 0) * rhs(0, 1) + lhs(2, 1) * rhs(1, 1) + lhs(2, 2) * rhs(2, 1),
                             lhs(2, 0) * rhs(0, 2) + lhs(2, 1) * rhs(1, 2) + lhs(2, 2) * rhs(2, 2));
  }
};
}

#endif
