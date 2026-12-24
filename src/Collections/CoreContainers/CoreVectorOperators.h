

#ifndef CORE_VECTOR_OPERATORS_H
#define CORE_VECTOR_OPERATORS_H

namespace simlib
{


template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncInvCosine, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t acos(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncInvCosine, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncInvSine, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t asin(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncInvSine, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncInvTangent, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t atan(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncInvTangent, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncRoundUp, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t ceil(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncRoundUp, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncCosine, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t cos(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncCosine, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncHypCosine, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t cosh(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncHypCosine, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncExpo, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t exp(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncExpo, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncMagnitude, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t abs(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncMagnitude, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncRoundDown, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t floor(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncRoundDown, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncNatLog, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t log(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncNatLog, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncDecLog, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t log10(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncDecLog, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncSine, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t sin(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncSine, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncHypSine, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t sinh(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncHypSine, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncRoot, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t sqrt(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncRoot, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncTangent, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t tan(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncTangent, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<FuncHypTangent, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t tanh(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<FuncHypTangent, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActFlip, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t
    operator-(const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActFlip, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActKeep, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t operator+(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActKeep, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActBitInvert, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t
    operator~(const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActBitInvert, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActPassthrough, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t
    EXPR_identity(const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActPassthrough, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class C1>
inline typename HandleFactory<UnaryExpr<ActInvert, typename TermFactory<Vector<T1, C1>>::Term_t>>::ExprHandle_t operator!(
    const Vector<T1, C1>& l)
{
  using ExprNode_t = UnaryExpr<ActInvert, typename TermFactory<Vector<T1, C1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<UnaryExpr<ActConvert<T1>, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t exprCast(
    const T1&,
    const Vector<T2, C2>& l)
{
  using ExprNode_t = UnaryExpr<ActConvert<T1>, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T2, C2>>::to_leaf(l)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator+(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator-(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator*(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRatio, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator/(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActRatio, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator%(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<Vector<T1, C1>>::Term_t,
                                      typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator&(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator|(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<Vector<T1, C1>>::Term_t,
                                      typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator^(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncScale2Pow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    ldexp(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncScale2Pow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    pow(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncPower, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    fmod(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    atan2(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncAngle2, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator<(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBelow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator<=(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAtMost, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator>(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAbove, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator>=(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAtLeast, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator==(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActEqual, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator!=(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActDiffer, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator&&(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator||(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAnyOf, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator<<(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActShiftLeft, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActShiftRight,
                                      typename TermFactory<Vector<T1, C1>>::Term_t,
                                      typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator>>(const Vector<T1, C1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActShiftRight, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator+(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator-(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator*(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRatio, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator/(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActRatio, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator%(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<Vector<T1, C1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator&(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator|(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<Vector<T1, C1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator^(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncScale2Pow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    ldexp(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncScale2Pow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    pow(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncPower, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    fmod(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    atan2(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncAngle2, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator<(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBelow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator<=(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAtMost, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator>(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAbove, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator>=(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAtLeast, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator==(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActEqual, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator!=(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActDiffer, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator&&(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator||(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAnyOf, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator<<(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActShiftLeft, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<BinaryExpr<ActShiftRight,
                                      typename TermFactory<Vector<T1, C1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator>>(const Vector<T1, C1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActShiftRight, typename TermFactory<Vector<T1, C1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator+(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActSum, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator-(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActDifference, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator*(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActProduct, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRatio, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator/(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActRatio, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator%(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActBitConj,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator&(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBitConj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator|(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBitDisj, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActBitMix,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator^(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBitMix, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncScale2Pow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    ldexp(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncScale2Pow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    pow(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncPower, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    fmod(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    atan2(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<FuncAngle2, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator<(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActBelow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator<=(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAtMost, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator>(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAbove, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator>=(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAtLeast, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator==(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActEqual, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator!=(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActDiffer, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator&&(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator||(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActAnyOf, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator<<(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActShiftLeft, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<BinaryExpr<ActShiftRight,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator>>(const ExprHandle<T1>& l, const Vector<T2, C2>& r)
{
  typedef BinaryExpr<ActShiftRight, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<Vector<T2, C2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator+(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator-(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActDifference, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator*(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActProduct, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRatio, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator/(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActRatio, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator%(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator&(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator|(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitDisj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator^(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBitMix, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncScale2Pow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    ldexp(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncScale2Pow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    pow(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncPower, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    fmod(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncRemainder, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    atan2(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncAngle2, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator<(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBelow, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator<=(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAtMost, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator>(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAbove, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator>=(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAtLeast, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator==(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActEqual, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator!=(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActDiffer, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator&&(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActConj, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator||(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAnyOf, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator<<(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActShiftLeft, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class C1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftRight, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator>>(const Vector<T1, C1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActShiftRight, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator+(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActSum, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator-(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActDifference, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator*(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActProduct, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRatio, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator/(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActRatio, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator%(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator&(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitConj, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator|(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitDisj, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator^(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBitMix, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncScale2Pow, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    ldexp(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<FuncScale2Pow, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    pow(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<FuncPower, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    fmod(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<FuncRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    atan2(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<FuncAngle2, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator<(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActBelow, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator<=(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActAtMost, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator>(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActAbove, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator>=(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActAtLeast, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator==(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActEqual, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator!=(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActDiffer, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator&&(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActConj, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator||(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActAnyOf, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}
#ifdef EXPR_ALLOW_SCALAR_SHIFT

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::ExprHandle_t
    operator<<(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActShiftLeft, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}

template<class T1, class T2, class C2>
inline typename HandleFactory<
    BinaryExpr<ActShiftRight, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>>::
    ExprHandle_t
    operator>>(const T1& l, const Vector<T2, C2>& r)
{
  using ExprNode_t = BinaryExpr<ActShiftRight, typename TermFactory<T1>::Term_t, typename TermFactory<Vector<T2, C2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<Vector<T2, C2>>::to_leaf(r)));
}
#endif

template<class T1, class C1, class T2, class T3>
inline typename HandleFactory<TrinaryExpr<FuncSelect,
                                       typename TermFactory<Vector<T1, C1>>::Term_t,
                                       typename TermFactory<T2>::Term_t,
                                       typename TermFactory<T3>::Term_t>>::ExprHandle_t
    mirror_sign(const Vector<T1, C1>& c, const T2& t, const T3& f)
{
  typedef TrinaryExpr<FuncSelect, typename TermFactory<Vector<T1, C1>>::Term_t, typename TermFactory<T2>::Term_t,
                      typename TermFactory<T3>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(
      ExprNode_t(TermFactory<Vector<T1, C1>>::to_leaf(c), TermFactory<T2>::to_leaf(t), TermFactory<T3>::to_leaf(f)));
}
#ifndef EXPR_OPERATOR_GUARD
#define EXPR_OPERATOR_GUARD

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncInvCosine, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t acos(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncInvCosine, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncInvSine, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t asin(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncInvSine, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncInvTangent, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t atan(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncInvTangent, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncRoundUp, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t ceil(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncRoundUp, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncCosine, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t cos(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncCosine, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncHypCosine, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t cosh(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncHypCosine, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncExpo, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t exp(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncExpo, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncMagnitude, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t abs(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncMagnitude, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncRoundDown, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t floor(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncRoundDown, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncNatLog, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t log(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncNatLog, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncDecLog, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t log10(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncDecLog, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncSine, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t sin(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncSine, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncHypSine, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t sinh(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncHypSine, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncRoot, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t sqrt(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncRoot, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncTangent, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t tan(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncTangent, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

template<class T1>
inline typename HandleFactory<UnaryExpr<FuncHypTangent, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t tanh(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<FuncHypTangent, typename TermFactory<ExprHandle<T1>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l)));
}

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

template<class T1>
inline typename HandleFactory<UnaryExpr<ActInvert, typename TermFactory<ExprHandle<T1>>::Term_t>>::ExprHandle_t operator!(
    const ExprHandle<T1>& l)
{
  using ExprNode_t = UnaryExpr<ActInvert, typename TermFactory<ExprHandle<T1>>::Term_t>;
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
    BinaryExpr<ActRatio, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator/(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActRatio, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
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
    BinaryExpr<FuncScale2Pow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    ldexp(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncScale2Pow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    pow(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncPower, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    fmod(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    atan2(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<FuncAngle2, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator<(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActBelow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator<=(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAtMost, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator>(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAbove, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator>=(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAtLeast, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator==(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActEqual, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator!=(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActDiffer, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator&&(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator||(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActAnyOf, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator<<(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActShiftLeft, typename TermFactory<ExprHandle<T1>>::Term_t,
                     typename TermFactory<ExprHandle<T2>>::Term_t>
      ExprNode_t;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<BinaryExpr<ActShiftRight,
                                      typename TermFactory<ExprHandle<T1>>::Term_t,
                                      typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator>>(const ExprHandle<T1>& l, const ExprHandle<T2>& r)
{
  typedef BinaryExpr<ActShiftRight, typename TermFactory<ExprHandle<T1>>::Term_t,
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
    BinaryExpr<ActRatio, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator/(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActRatio, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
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
    BinaryExpr<FuncScale2Pow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    ldexp(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncScale2Pow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    pow(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncPower, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    fmod(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncRemainder, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    atan2(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<FuncAngle2, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator<(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActBelow, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator<=(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAtMost, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator>(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAbove, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator>=(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAtLeast, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator==(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActEqual, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator!=(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActDiffer, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator&&(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActConj, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator||(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActAnyOf, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::ExprHandle_t
    operator<<(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActShiftLeft, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<ExprHandle<T1>>::to_leaf(l), TermFactory<T2>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftRight, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>>::
    ExprHandle_t
    operator>>(const ExprHandle<T1>& l, const T2& r)
{
  using ExprNode_t = BinaryExpr<ActShiftRight, typename TermFactory<ExprHandle<T1>>::Term_t, typename TermFactory<T2>::Term_t>;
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
    BinaryExpr<ActRatio, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator/(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActRatio, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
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

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncScale2Pow, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    ldexp(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<FuncScale2Pow, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncPower, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    pow(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<FuncPower, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    fmod(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<FuncRemainder, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<FuncAngle2, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    atan2(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<FuncAngle2, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActBelow, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator<(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActBelow, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtMost, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator<=(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActAtMost, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAbove, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator>(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActAbove, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAtLeast, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator>=(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActAtLeast, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActEqual, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator==(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActEqual, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActDiffer, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator!=(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActDiffer, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActConj, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator&&(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActConj, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActAnyOf, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator||(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActAnyOf, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}
#ifdef EXPR_ALLOW_SCALAR_SHIFT

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftLeft, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::ExprHandle_t
    operator<<(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActShiftLeft, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}

template<class T1, class T2>
inline typename HandleFactory<
    BinaryExpr<ActShiftRight, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>>::
    ExprHandle_t
    operator>>(const T1& l, const ExprHandle<T2>& r)
{
  using ExprNode_t = BinaryExpr<ActShiftRight, typename TermFactory<T1>::Term_t, typename TermFactory<ExprHandle<T2>>::Term_t>;
  return HandleFactory<ExprNode_t>::to_leaf(ExprNode_t(TermFactory<T1>::to_leaf(l), TermFactory<ExprHandle<T2>>::to_leaf(r)));
}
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
inline Vector<T1, C1>& assign(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActStore(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator+=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActSumInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator-=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActDifferenceInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator*=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActProductInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator/=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActRatioInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator%=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActRemainderInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator|=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitDisjInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator&=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitConjInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator^=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActBitMixInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator<<=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActShiftLeftInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

template<class T1, class C1, class RHS>
inline Vector<T1, C1>& operator>>=(Vector<T1, C1>& lhs, const RHS& rhs)
{
  using Term_t = typename TermFactory<RHS>::Term_t;
  tally_walker_energies(lhs, ActShiftRightInto(), HandleFactory<Term_t>::to_leaf(TermFactory<RHS>::to_leaf(rhs)));
  return lhs;
}

}

#endif
