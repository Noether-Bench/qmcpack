

#ifndef CORE_PARTICLEARRAY_OPERATORS_H
#define CORE_PARTICLEARRAY_OPERATORS_H



namespace simlib
{
template<class T1>
inline typename HandleFactory<UnaryExpr<ActFlip, typename TermFactory<ParticleArray<T1>>::Term_t>>::ExprHandle_t
    operator-(const ParticleArray<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActFlip, typename TermFactory<ParticleArray<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<ActKeep, typename TermFactory<ParticleArray<T1>>::Term_t>>::ExprHandle_t
    operator+(const ParticleArray<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActKeep, typename TermFactory<ParticleArray<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<ActBitInvert, typename TermFactory<ParticleArray<T1>>::Term_t>>::ExprHandle_t
    operator~(const ParticleArray<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActBitInvert, typename TermFactory<ParticleArray<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<ActPassthrough, typename TermFactory<ParticleArray<T1>>::Term_t>>::ExprHandle_t
    EXPR_identity(const ParticleArray<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActPassthrough, typename TermFactory<ParticleArray<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l)));
}

template<class T1, class T2>
inline typename HandleFactory<UnaryExpr<ActConvert<T1>, typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    exprCast(const T1&, const ParticleArray<T2>& l)
{
  using ExprNode_t = UnaryExpr<ActConvert<T1>, typename TermFactory<ParticleArray<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T2>>::to_leaf(l)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActSum,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator+(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActDifference,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator-(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActProduct,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator*(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActRemainder,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator%(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator&(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitDisj,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator|(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator^(const ParticleArray<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator+(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActDifference,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator-(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActProduct,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator*(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator%(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator&(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitDisj,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator|(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<ParticleArray<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator^(const ParticleArray<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ParticleArray<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator+(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActDifference,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator-(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActProduct,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator*(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator%(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator&(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitDisj,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator|(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator^(const ExprHandle<T1>& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator+(const ParticleArray<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator-(const ParticleArray<T1>& l, const T2& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator*(const ParticleArray<T1>& l, const T2& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator%(const ParticleArray<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator&(const ParticleArray<T1>& l, const T2& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator|(const ParticleArray<T1>& l, const T2& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator^(const ParticleArray<T1>& l, const T2& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator+(const T1& l, const ParticleArray<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator-(const T1& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator*(const T1& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::ExprHandle_t
    operator%(const T1& l, const ParticleArray<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator&(const T1& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator|(const T1& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>>::
    ExprHandle_t
    operator^(const T1& l, const ParticleArray<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<ParticleArray<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ParticleArray<T2>>::to_leaf(r)));
}
#ifdef EXPR_ALLOW_SCALAR_SHIFT
#endif

template<class T1, class T2, class T3>
inline typename HandleFactory<TrinaryExpr<FuncSelect,
                                       typename TermFactory<ParticleArray<T1>>::Term_t,
                                       typename TermFactory<T2>::Term_t,
                                       typename TermFactory<T3>::Term_t>>::ExprHandle_t
    mirror_sign(const ParticleArray<T1>& c, const T2& t, const T3& f)
{
  typedef TrinaryExpr<FuncSelect, typename TermFactory<ParticleArray<T1>>::Term_t, typename TermFactory<T2>::Term_t,
                      typename TermFactory<T3>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<ParticleArray<T1>>::to_leaf(c), TermFactory<T2>::to_leaf(t), TermFactory<T3>::to_leaf(f)));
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

template<class T1, class RHS>
inline ParticleArray<T1>& assign(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActStore(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator+=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActSumInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator-=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActDifferenceInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator*=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActProductInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator%=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActRemainderInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator|=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitDisjInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator&=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitConjInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class RHS>
inline ParticleArray<T1>& operator^=(ParticleArray<T1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitMixInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T>
struct TermFactory<ParticleArray<T>>
{
  using Term_t = BorrowedLeaf<ParticleArray<T>>;
  inline static Term_t to_leaf(const ParticleArray<T>& a) { return Term_t(a); }
};

class ArraySizeLeaf
{
public:
  ArraySizeLeaf(int s) : first_extent(s) {}
  ArraySizeLeaf(const ArraySizeLeaf& src_copy) : first_extent(src_copy.first_extent) {}
  bool operator()(int s) const { return first_extent == s; }

private:
  int first_extent;
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, ArraySizeLeaf>
{
  using Elem_t = bool;
  inline static bool apply(const ConstantLeaf<T>&, const ArraySizeLeaf&)
  {
    return true;
  }
};

template<class T>
struct TermFunctor<ParticleArray<T>, ArraySizeLeaf>
{
  using Elem_t = bool;
  inline static bool apply(const ParticleArray<T>& v, const ArraySizeLeaf& s) { return s(v.size()); }
};


template<class T>
struct TermFunctor<ParticleArray<T>, IndexLeaf1>
{
  using Elem_t = T;
  inline static Elem_t apply(const ParticleArray<T>& vec, const IndexLeaf1& f) { return vec[f.valBuf()]; }
};

template<class T, class Op, class RHS>
inline void tally_walker_energies(ParticleArray<T>& lhs, const Op& op, const ExprHandle<RHS>& rhs)
{
  if (visitTree(rhs, ArraySizeLeaf(lhs.size()), AndMerge()))
  {
    for (int i = 0; i < lhs.size(); ++i)
    {
      op(lhs[i], visitTree(rhs, IndexLeaf1(i), ActMerge()));
    }
  }
  else
  {
    throw std::runtime_error("Error in tally_walker_energies: LHS and RHS don't conform in ParticleArray.");
  }
}

template<class T>
std::ostream& operator<<(std::ostream& out, const ParticleArray<T>& rhs)
{
  for (int i = 0; i < rhs.size(); i++)
    out << rhs[i] << std::endl;
  return out;
}

}
#endif
