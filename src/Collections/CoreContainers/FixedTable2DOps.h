

#ifndef CORE_FIXEDTABLE2D_OPERATORS_H
#define CORE_FIXEDTABLE2D_OPERATORS_H

namespace simlib
{

template<class T1, class T2, class OP, unsigned D1, unsigned D2>
struct AssignDispatch<FixedTable2D<T1, D1, D2>, FixedTable2D<T2, D1, D2>, OP>
{
  inline static void apply(FixedTable2D<T1, D1, D2>& lhs, const FixedTable2D<T2, D1, D2>& rhs, OP op)
  {
    for (unsigned d = 0; d < D1 * D2; ++d)
      op(lhs[d], rhs[d]);
  }
};

template<class T1, class T2, class OP, unsigned D1, unsigned D2>
struct AssignDispatch<FixedTable2D<T1, D1, D2>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, D1, D2>& lhs, const T2& rhs, OP op)
  {
    for (unsigned d = 0; d < D1 * D2; ++d)
      op(lhs[d], rhs);
  }
};



template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 1, 1>, FixedTable2D<T2, 1, 1>, OP>
{
  inline static void apply(FixedTable2D<T1, 1, 1>& lhs, const FixedTable2D<T2, 1, 1>& rhs, OP op) { op(lhs[0], rhs[0]); }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 1, 1>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 1, 1>& lhs, const T2& rhs, OP op) { op(lhs[0], rhs); }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 1, 2>, FixedTable2D<T2, 1, 2>, OP>
{
  inline static void apply(FixedTable2D<T1, 1, 2>& lhs, const FixedTable2D<T2, 1, 2>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 1, 2>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 1, 2>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 2, 1>, FixedTable2D<T2, 2, 1>, OP>
{
  inline static void apply(FixedTable2D<T1, 2, 1>& lhs, const FixedTable2D<T2, 2, 1>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 2, 1>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 2, 1>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 1, 3>, FixedTable2D<T2, 1, 3>, OP>
{
  inline static void apply(FixedTable2D<T1, 1, 3>& lhs, const FixedTable2D<T2, 1, 3>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 1, 3>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 1, 3>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 3, 1>, FixedTable2D<T2, 3, 1>, OP>
{
  inline static void apply(FixedTable2D<T1, 3, 1>& lhs, const FixedTable2D<T2, 3, 1>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 3, 1>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 3, 1>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 2, 2>, FixedTable2D<T2, 2, 2>, OP>
{
  inline static void apply(FixedTable2D<T1, 2, 2>& lhs, const FixedTable2D<T2, 2, 2>& rhs, OP op)
  {
    op(lhs[0], rhs[0]);
    op(lhs[1], rhs[1]);
    op(lhs[2], rhs[2]);
    op(lhs[3], rhs[3]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 2, 2>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 2, 2>& lhs, const T2& rhs, OP op)
  {
    op(lhs[0], rhs);
    op(lhs[1], rhs);
    op(lhs[2], rhs);
    op(lhs[3], rhs);
  }
};


template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 3, 3>, FixedTable2D<T2, 3, 3>, OP>
{
  inline static void apply(FixedTable2D<T1, 3, 3>& lhs, const FixedTable2D<T2, 3, 3>& rhs, OP op)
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
struct AssignDispatch<FixedTable2D<T1, 3, 3>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 3, 3>& lhs, const T2& rhs, OP op)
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


template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 4, 4>, FixedTable2D<T2, 4, 4>, OP>
{
  inline static void apply(FixedTable2D<T1, 4, 4>& lhs, const FixedTable2D<T2, 4, 4>& rhs, OP op)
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
    op(lhs[9], rhs[9]);
    op(lhs[10], rhs[10]);
    op(lhs[11], rhs[11]);
    op(lhs[12], rhs[12]);
    op(lhs[13], rhs[13]);
    op(lhs[14], rhs[14]);
    op(lhs[15], rhs[15]);
  }
};

template<class T1, class T2, class OP>
struct AssignDispatch<FixedTable2D<T1, 4, 4>, T2, OP>
{
  inline static void apply(FixedTable2D<T1, 4, 4>& lhs, const T2& rhs, OP op)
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
    op(lhs[9], rhs);
    op(lhs[10], rhs);
    op(lhs[11], rhs);
    op(lhs[12], rhs);
    op(lhs[13], rhs);
    op(lhs[14], rhs);
    op(lhs[15], rhs);
  }
};



template<class T1, class T2, class OP, unsigned D1, unsigned D2>
struct BinaryDispatch<FixedTable2D<T1, D1, D2>, FixedTable2D<T2, D1, D2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, D1, D2> apply(const FixedTable2D<T1, D1, D2>& lhs,
                                                 const FixedTable2D<T2, D1, D2>& rhs,
                                                 OP op)
  {
    FixedTable2D<Elem_t, D1, D2> ret;
    for (unsigned d = 0; d < D1 * D2; ++d)
      ret[d] = op(lhs[d], rhs[d]);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D1, unsigned D2>
struct BinaryDispatch<FixedTable2D<T1, D1, D2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, D1, D2> apply(const FixedTable2D<T1, D1, D2>& lhs, const T2& rhs, OP op)
  {
    FixedTable2D<Elem_t, D1, D2> ret;
    for (unsigned d = 0; d < D1 * D2; ++d)
      ret[d] = op(lhs[d], rhs);
    return ret;
  }
};

template<class T1, class T2, class OP, unsigned D1, unsigned D2>
struct BinaryDispatch<T1, FixedTable2D<T2, D1, D2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, D1, D2> apply(const T1& lhs, const FixedTable2D<T2, D1, D2>& rhs, OP op)
  {
    FixedTable2D<Elem_t, D1, D2> ret;
    for (unsigned d = 0; d < D1 * D2; ++d)
      ret[d] = op(lhs, rhs[d]);
    return ret;
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 1, 1>, FixedTable2D<T2, 1, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 1> apply(const FixedTable2D<T1, 1, 1>& lhs, const FixedTable2D<T2, 1, 1>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 1>(op(lhs[0], rhs[0]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 1, 1>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 1> apply(const FixedTable2D<T1, 1, 1>& lhs, const T2& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 1>(op(lhs[0], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedTable2D<T2, 1, 1>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 1> apply(const T1& lhs, const FixedTable2D<T2, 1, 1>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 1>(op(lhs, rhs[0]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 1, 2>, FixedTable2D<T2, 1, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 2> apply(const FixedTable2D<T1, 1, 2>& lhs, const FixedTable2D<T2, 1, 2>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 2>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 1, 2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 2> apply(const FixedTable2D<T1, 1, 2>& lhs, const T2& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 2>(op(lhs[0], rhs), op(lhs[1], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedTable2D<T2, 1, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 2> apply(const T1& lhs, const FixedTable2D<T2, 1, 2>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 2>(op(lhs, rhs[0]), op(lhs, rhs[1]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 1, 3>, FixedTable2D<T2, 1, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 3> apply(const FixedTable2D<T1, 1, 3>& lhs, const FixedTable2D<T2, 1, 3>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 3>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 1, 3>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 3> apply(const FixedTable2D<T1, 1, 3>& lhs, const T2& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 3>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedTable2D<T2, 1, 3>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 1, 3> apply(const T1& lhs, const FixedTable2D<T2, 1, 3>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 1, 3>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]));
  }
};


template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 2, 2>, FixedTable2D<T2, 2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 2, 2> apply(const FixedTable2D<T1, 2, 2>& lhs, const FixedTable2D<T2, 2, 2>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 2, 2>(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]), op(lhs[3], rhs[3]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 2, 2>, T2, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 2, 2> apply(const FixedTable2D<T1, 2, 2>& lhs, const T2& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 2, 2>(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs), op(lhs[3], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedTable2D<T2, 2, 2>, OP>
{
  using Elem_t = typename BinaryResult<T1, T2, OP>::Elem_t;
  inline static FixedTable2D<Elem_t, 2, 2> apply(const T1& lhs, const FixedTable2D<T2, 2, 2>& rhs, OP op)
  {
    return FixedTable2D<Elem_t, 2, 2>(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]), op(lhs, rhs[3]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 3, 3>, FixedTable2D<T2, 3, 3>, OP>
{
  using Elem_t   = typename BinaryResult<T1, T2, OP>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 3, 3>;
  inline static Result_t apply(const FixedTable2D<T1, 3, 3>& lhs, const FixedTable2D<T2, 3, 3>& rhs, OP op)
  {
    return Result_t(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]), op(lhs[3], rhs[3]), op(lhs[4], rhs[4]),
                    op(lhs[5], rhs[5]), op(lhs[6], rhs[6]), op(lhs[7], rhs[7]), op(lhs[8], rhs[8]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 3, 3>, T2, OP>
{
  using Elem_t   = typename BinaryResult<T1, T2, OP>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 3, 3>;
  inline static Result_t apply(const FixedTable2D<T1, 3, 3>& lhs, T2 rhs, OP op)
  {
    return Result_t(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs), op(lhs[3], rhs), op(lhs[4], rhs),
                    op(lhs[5], rhs), op(lhs[6], rhs), op(lhs[7], rhs), op(lhs[8], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedTable2D<T2, 3, 3>, OP>
{
  using Elem_t   = typename BinaryResult<T1, T2, OP>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 3, 3>;
  inline static Result_t apply(T1 lhs, const FixedTable2D<T2, 3, 3>& rhs, OP op)
  {
    return Result_t(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]), op(lhs, rhs[3]), op(lhs, rhs[4]),
                    op(lhs, rhs[5]), op(lhs, rhs[6]), op(lhs, rhs[7]), op(lhs, rhs[8]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 4, 4>, FixedTable2D<T2, 4, 4>, OP>
{
  using Elem_t   = typename BinaryResult<T1, T2, OP>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 4, 4>;
  inline static Result_t apply(const FixedTable2D<T1, 4, 4>& lhs, const FixedTable2D<T2, 4, 4>& rhs, OP op)
  {
    return Result_t(op(lhs[0], rhs[0]), op(lhs[1], rhs[1]), op(lhs[2], rhs[2]), op(lhs[3], rhs[3]), op(lhs[4], rhs[4]),
                    op(lhs[5], rhs[5]), op(lhs[6], rhs[6]), op(lhs[7], rhs[7]), op(lhs[8], rhs[8]), op(lhs[9], rhs[9]),
                    op(lhs[10], rhs[10]), op(lhs[11], rhs[11]), op(lhs[12], rhs[12]), op(lhs[13], rhs[13]),
                    op(lhs[14], rhs[14]), op(lhs[15], rhs[15]));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<FixedTable2D<T1, 4, 4>, T2, OP>
{
  using Elem_t   = typename BinaryResult<T1, T2, OP>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 4, 4>;
  inline static Result_t apply(const FixedTable2D<T1, 4, 4>& lhs, T2 rhs, OP op)
  {
    return Result_t(op(lhs[0], rhs), op(lhs[1], rhs), op(lhs[2], rhs), op(lhs[3], rhs), op(lhs[4], rhs),
                    op(lhs[5], rhs), op(lhs[6], rhs), op(lhs[7], rhs), op(lhs[8], rhs), op(lhs[9], rhs),
                    op(lhs[10], rhs), op(lhs[11], rhs), op(lhs[12], rhs), op(lhs[13], rhs), op(lhs[14], rhs),
                    op(lhs[15], rhs));
  }
};

template<class T1, class T2, class OP>
struct BinaryDispatch<T1, FixedTable2D<T2, 4, 4>, OP>
{
  using Elem_t   = typename BinaryResult<T1, T2, OP>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 4, 4>;
  inline static Result_t apply(T1 lhs, const FixedTable2D<T2, 4, 4>& rhs, OP op)
  {
    return Result_t(op(lhs, rhs[0]), op(lhs, rhs[1]), op(lhs, rhs[2]), op(lhs, rhs[3]), op(lhs, rhs[4]),
                    op(lhs, rhs[5]), op(lhs, rhs[6]), op(lhs, rhs[7]), op(lhs, rhs[8]), op(lhs, rhs[9]),
                    op(lhs, rhs[10]), op(lhs, rhs[11]), op(lhs, rhs[12]), op(lhs, rhs[13]), op(lhs, rhs[14]),
                    op(lhs, rhs[15]));
  }
};

template<class T1, unsigned D1, unsigned D2>
inline FixedTable2D<T1, D2, D1> operator!(const FixedTable2D<T1, D1, D2>& a)
{
  FixedTable2D<T1, D1, D2> res;
  for (int i = 0; i < D1; i++)
    for (int j = 0; j < D2; j++)
      res(i, j) = a(j, i);
  return res;
}

template<class T1>
inline FixedTable2D<T1, 3, 3> operator!(const FixedTable2D<T1, 3, 3>& a)
{
  return FixedTable2D<T1, 3, 3>(a(0, 0), a(1, 0), a(2, 0), a(0, 1), a(1, 1), a(2, 1), a(0, 2), a(1, 2), a(2, 2));
}

template<class T1>
inline FixedTable2D<T1, 4, 4> operator!(const FixedTable2D<T1, 4, 4>& a)
{
  return FixedTable2D<T1, 4, 4>(a(0, 0), a(1, 0), a(2, 0), a(3, 0), a(0, 1), a(1, 1), a(2, 1), a(3, 1), a(0, 2), a(1, 2),
                              a(2, 2), a(3, 2), a(0, 3), a(1, 3), a(2, 3), a(3, 3));
}

template<class T1, class T2, unsigned D1, unsigned D2, unsigned D3>
struct DotDispatch<FixedTable2D<T1, D1, D2>, FixedTable2D<T2, D2, D3>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, D1, D3>;
  inline static Result_t apply(const FixedTable2D<T1, D1, D2>& lhs, const FixedTable2D<T2, D2, D3>& rhs)
  {
    Result_t res;
    for (int i = 0; i < D1; i++)
      for (int j = 0; j < D3; j++)
      {
        Elem_t tmp = 0.0e0;
        for (int k = 0; k < D2; k++)
          tmp += lhs(i, k) * rhs(k, j);
        res(i, j) = tmp;
      }
    return res;
  }
};

template<class T1, class T2>
struct DotDispatch<FixedTable2D<T1, 3, 3>, FixedTable2D<T2, 3, 3>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 3, 3>;
  inline static Result_t apply(const FixedTable2D<T1, 3, 3>& lhs, const FixedTable2D<T2, 3, 3>& rhs)
  {
    return Result_t(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0) + lhs(0, 2) * rhs(2, 0),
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

template<class T1, class T2, unsigned D1, unsigned D2>
struct DotDispatch<FixedTable2D<T1, D1, D2>, FixedVector<T2, D2>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedVector<Elem_t, D1>;
  inline static Result_t apply(const FixedTable2D<T1, D1, D2>& lhs, const FixedVector<T2, D2>& rhs)
  {
    Result_t res;
    for (int i = 0; i < D1; i++)
    {
      res(i) = lhs(i, 0) * rhs(0);
      for (int j = 1; j < D2; j++)
        res(i) += lhs(i, j) * rhs(j);
    }
    return res;
  }
};

template<class T1, class T2, unsigned D1, unsigned D2>
struct DotDispatch<FixedVector<T1, D1>, FixedTable2D<T2, D1, D2>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedVector<Elem_t, D2>;
  inline static Result_t apply(const FixedVector<T1, D1>& lhs, const FixedTable2D<T2, D1, D2>& rhs)
  {
    Result_t res;
    for (int i = 0; i < D2; i++)
    {
      res(i) = lhs(0) * rhs(0, i);
      for (int j = 1; j < D1; j++)
        res(i) += lhs(j) * rhs(j, i);
    }
    return res;
  }
};


template<class T1, class T2>
struct DotDispatch<FixedTable2D<T1, 3, 3>, FixedVector<T2, 3>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedVector<Elem_t, 3>;
  inline static Result_t apply(const FixedTable2D<T1, 3, 3>& lhs, const FixedVector<T2, 3>& rhs)
  {
    return Result_t(lhs(0, 0) * rhs(0) + lhs(0, 1) * rhs(1) + lhs(0, 2) * rhs(2),
                    lhs(1, 0) * rhs(0) + lhs(1, 1) * rhs(1) + lhs(1, 2) * rhs(2),
                    lhs(2, 0) * rhs(0) + lhs(2, 1) * rhs(1) + lhs(2, 2) * rhs(2));
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 3>, FixedTable2D<T2, 3, 3>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedVector<Elem_t, 3>;
  inline static Result_t apply(const FixedVector<T1, 3>& lhs, const FixedTable2D<T2, 3, 3>& rhs)
  {
    return Result_t(lhs(0) * rhs(0, 0) + lhs(1) * rhs(1, 0) + lhs(2) * rhs(2, 0),
                    lhs(0) * rhs(0, 1) + lhs(1) * rhs(1, 1) + lhs(2) * rhs(2, 1),
                    lhs(0) * rhs(0, 2) + lhs(1) * rhs(1, 2) + lhs(2) * rhs(2, 2));
  }
};

template<class T1, class T2>
struct DotDispatch<FixedTable2D<T1, 4, 4>, FixedVector<T2, 4>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedVector<Elem_t, 4>;
  inline static Result_t apply(const FixedTable2D<T1, 4, 4>& lhs, const FixedVector<T2, 4>& rhs)
  {
    return Result_t(lhs(0, 0) * rhs(0) + lhs(0, 1) * rhs(1) + lhs(0, 2) * rhs(2) + lhs(0, 3) * rhs(3),
                    lhs(1, 0) * rhs(0) + lhs(1, 1) * rhs(1) + lhs(1, 2) * rhs(2) + lhs(1, 3) * rhs(3),
                    lhs(2, 0) * rhs(0) + lhs(2, 1) * rhs(1) + lhs(2, 2) * rhs(2) + lhs(2, 3) * rhs(3),
                    lhs(3, 0) * rhs(0) + lhs(3, 1) * rhs(1) + lhs(3, 2) * rhs(2) + lhs(3, 3) * rhs(3));
  }
};

template<class T1, class T2>
struct DotDispatch<FixedVector<T1, 4>, FixedTable2D<T2, 4, 4>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedVector<Elem_t, 4>;
  inline static Result_t apply(const FixedVector<T1, 4>& lhs, const FixedTable2D<T2, 4, 4>& rhs)
  {
    return Result_t(lhs(0) * rhs(0, 0) + lhs(1) * rhs(1, 0) + lhs(2) * rhs(2, 0) + lhs(3) * rhs(3, 0),
                    lhs(0) * rhs(0, 1) + lhs(1) * rhs(1, 1) + lhs(2) * rhs(2, 1) + lhs(3) * rhs(3, 1),
                    lhs(0) * rhs(0, 2) + lhs(1) * rhs(1, 2) + lhs(2) * rhs(2, 2) + lhs(3) * rhs(3, 2),
                    lhs(0) * rhs(0, 3) + lhs(1) * rhs(1, 3) + lhs(2) * rhs(2, 3) + lhs(3) * rhs(3, 3));
  }
};


template<class T1, class T2>
struct DotDispatch<FixedTable2D<T1, 4, 4>, FixedTable2D<T2, 4, 4>>
{
  using Elem_t   = typename BinaryResult<T1, T2, ActProduct>::Elem_t;
  using Result_t = FixedTable2D<Elem_t, 4, 4>;
  inline static Result_t apply(const FixedTable2D<T1, 4, 4>& lhs, const FixedTable2D<T2, 4, 4>& rhs)
  {
    return Result_t(lhs(0, 0) * rhs(0, 0) + lhs(0, 1) * rhs(1, 0) + lhs(0, 2) * rhs(2, 0) + lhs(0, 3) * rhs(3, 0),
                    lhs(0, 0) * rhs(0, 1) + lhs(0, 1) * rhs(1, 1) + lhs(0, 2) * rhs(2, 1) + lhs(0, 3) * rhs(3, 1),
                    lhs(0, 0) * rhs(0, 2) + lhs(0, 1) * rhs(1, 2) + lhs(0, 2) * rhs(2, 2) + lhs(0, 3) * rhs(3, 2),
                    lhs(0, 0) * rhs(0, 3) + lhs(0, 1) * rhs(1, 3) + lhs(0, 2) * rhs(2, 3) + lhs(0, 3) * rhs(3, 3),
                    lhs(1, 0) * rhs(0, 0) + lhs(1, 1) * rhs(1, 0) + lhs(1, 2) * rhs(2, 0) + lhs(1, 3) * rhs(3, 0),
                    lhs(1, 0) * rhs(0, 1) + lhs(1, 1) * rhs(1, 1) + lhs(1, 2) * rhs(2, 1) + lhs(1, 3) * rhs(3, 1),
                    lhs(1, 0) * rhs(0, 2) + lhs(1, 1) * rhs(1, 2) + lhs(1, 2) * rhs(2, 2) + lhs(1, 3) * rhs(3, 2),
                    lhs(1, 0) * rhs(0, 3) + lhs(1, 1) * rhs(1, 3) + lhs(1, 2) * rhs(2, 3) + lhs(1, 3) * rhs(3, 3),
                    lhs(2, 0) * rhs(0, 0) + lhs(2, 1) * rhs(1, 0) + lhs(2, 2) * rhs(2, 0) + lhs(2, 3) * rhs(3, 0),
                    lhs(2, 0) * rhs(0, 1) + lhs(2, 1) * rhs(1, 1) + lhs(2, 2) * rhs(2, 1) + lhs(2, 3) * rhs(3, 1),
                    lhs(2, 0) * rhs(0, 2) + lhs(2, 1) * rhs(1, 2) + lhs(2, 2) * rhs(2, 2) + lhs(2, 3) * rhs(3, 2),
                    lhs(2, 0) * rhs(0, 3) + lhs(2, 1) * rhs(1, 3) + lhs(2, 2) * rhs(2, 3) + lhs(2, 3) * rhs(3, 3),
                    lhs(3, 0) * rhs(0, 0) + lhs(3, 1) * rhs(1, 0) + lhs(3, 2) * rhs(2, 0) + lhs(3, 3) * rhs(3, 0),
                    lhs(3, 0) * rhs(0, 1) + lhs(3, 1) * rhs(1, 1) + lhs(3, 2) * rhs(2, 1) + lhs(3, 3) * rhs(3, 1),
                    lhs(3, 0) * rhs(0, 2) + lhs(3, 1) * rhs(1, 2) + lhs(3, 2) * rhs(2, 2) + lhs(3, 3) * rhs(3, 2),
                    lhs(3, 0) * rhs(0, 3) + lhs(3, 1) * rhs(1, 3) + lhs(3, 2) * rhs(2, 3) + lhs(3, 3) * rhs(3, 3));
  }
};

}
#endif
