
#ifndef CORE_TABLE2DOPERATOR_H
#define CORE_TABLE2DOPERATOR_H


namespace simlib
{
template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActFlip, typename TermFactory<Table2D<T1, C1>>::Term_t>>::ExprHandle_t
    operator-(const Table2D<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActFlip, typename TermFactory<Table2D<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActKeep, typename TermFactory<Table2D<T1, C1>>::Term_t>>::ExprHandle_t operator+(
    const Table2D<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActKeep, typename TermFactory<Table2D<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActBitInvert, typename TermFactory<Table2D<T1, C1>>::Term_t>>::ExprHandle_t
    operator~(const Table2D<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActBitInvert, typename TermFactory<Table2D<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActPassthrough, typename TermFactory<Table2D<T1, C1>>::Term_t>>::ExprHandle_t
    EXPR_identity(const Table2D<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActPassthrough, typename TermFactory<Table2D<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<UnaryExpr<ActConvert<T1>, typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t exprCast(
    const T1&,
    const Table2D<T2, C2>& l)
{
  using ExprNode_t = UnaryExpr<ActConvert<T1>, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T2, C2>>::to_leaf(l)));
}

template<class Act, class T1, class C1, class T2, class C2>
using TableTableExpr =
    BinaryExpr<Act, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;

template<class Act, class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<Act, T1, C1, T2, C2>>::ExprHandle_t makeTableTableExpr(const Table2D<T1, C1>& l,
                                                                                                 const Table2D<T2, C2>& r)
{
  using ExprNode_t = TableTableExpr<Act, T1, C1, T2, C2>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActSum, T1, C1, T2, C2>>::ExprHandle_t operator+(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActSum>(l, r);
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActDifference, T1, C1, T2, C2>>::ExprHandle_t operator-(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActDifference>(l, r);
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActProduct, T1, C1, T2, C2>>::ExprHandle_t operator*(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActProduct>(l, r);
}
template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActRemainder, T1, C1, T2, C2>>::ExprHandle_t operator%(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActRemainder>(l, r);
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActBitConj, T1, C1, T2, C2>>::ExprHandle_t operator&(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActBitConj>(l, r);
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActBitDisj, T1, C1, T2, C2>>::ExprHandle_t operator|(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActBitDisj>(l, r);
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<TableTableExpr<ActBitMix, T1, C1, T2, C2>>::ExprHandle_t operator^(const Table2D<T1, C1>& l,
                                                                                           const Table2D<T2, C2>& r)
{
  return makeTableTableExpr<ActBitMix>(l, r);
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator+(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator-(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<Table2D<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator*(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<Table2D<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator%(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<Table2D<T1, C1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator&(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<Table2D<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator|(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<Table2D<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<Table2D<T1, C1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator^(const Table2D<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<Table2D<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator+(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator-(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator*(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator%(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator&(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator|(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator^(const ExprHandle<T1>& l, const Table2D<T2, C2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Table2D<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator+(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator-(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActDifference, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator*(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActProduct, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator%(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator&(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitConj, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator|(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitDisj, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator^(const Table2D<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitMix, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator+(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator-(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator*(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator%(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator&(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::ExprHandle_t
    operator|(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator^(const T1& l, const Table2D<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<Table2D<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Table2D<T2, C2>>::to_leaf(r)));
}
#ifdef EXPR_ALLOW_SCALAR_SHIFT
#endif

template<class T1, class C1, class T2, class T3>
inline typename HandleFactory<TrinaryExpr<FuncSelect,
                                       typename TermFactory<Table2D<T1, C1>>::Term_t,
                                       typename TermFactory<T2>::Term_t,
                                       typename TermFactory<T3>::Term_t>>::ExprHandle_t
    mirror_sign(const Table2D<T1, C1>& c, const T2& t, const T3& f)
{
  typedef TrinaryExpr<FuncSelect, typename TermFactory<Table2D<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t,
                      typename TermFactory<T3>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<Table2D<T1, C1>>::to_leaf(c), TermFactory<T2>::to_leaf(t), TermFactory<T3>::to_leaf(f)));
}
#ifndef EXPR_OPERATOR_GUARD
#define EXPR_OPERATOR_GUARD

template<class T1>
inline typename HandleFactory<UnaryExpr<ActFlip, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t
    operator-(const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActFlip, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<ActKeep, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t operator+(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActKeep, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<ActBitInvert, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t
    operator~(const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActBitInvert, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<ActPassthrough, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t
    EXPR_identity(const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActPassthrough, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1, class T2>
inline typename HandleFactory<UnaryExpr<ActConvert<T1>, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t exprCast(
    const T1&,
    const ExprHandle<T2>& l)
{
  using ExprNode_t = UnaryExpr<ActConvert<T1>, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T2>>::to_leaf(l)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator+(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator-(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator*(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator%(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator&(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator|(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator^(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator+(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator-(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator*(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator%(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator&(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator|(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator^(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitMix, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator+(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator-(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator*(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator%(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator&(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator|(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator^(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}
#ifdef EXPR_ALLOW_SCALAR_SHIFT
#endif

template<class T1, class T2, class T3>
inline typename HandleFactory<TrinaryExpr<FuncSelect,
                                       typename TermFactory<ExprHandle<T1>>::Term_t,
                                       typename TermFactory<T2>::Term_t,
                                       typename TermFactory<T3>::Term_t>>::ExprHandle_t
    mirror_sign(const ExprHandle<T1>& c, const T2& t, const T3& f)
{
  typedef TrinaryExpr<FuncSelect, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t,
                      typename TermFactory<T3>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(c), TermFactory<T2>::to_leaf(t), TermFactory<T3>::to_leaf(f)));
}
#endif

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& assign(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActStore(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator+=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActSumInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator-=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActDifferenceInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator*=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActProductInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator%=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActRemainderInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator|=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitDisjInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator&=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitConjInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Table2D<T1, C1>& operator^=(Table2D<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitMixInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

}

#endif

