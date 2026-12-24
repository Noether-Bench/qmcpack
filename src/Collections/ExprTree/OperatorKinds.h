
#include <cstdlib>
#include <cmath>

#ifndef EXPRTREE_OPERATORKINDS_H
#define EXPRTREE_OPERATORKINDS_H

namespace simlib
{


struct FuncInvCosine
{
  EXPR_EMPTY_CONSTRUCTORS(FuncInvCosine)
  template<class T>
  inline typename UnaryResult<T, FuncInvCosine>::Elem_t operator()(const T& a) const
  {
    return (acos(a));
  }
};

struct FuncInvSine
{
  EXPR_EMPTY_CONSTRUCTORS(FuncInvSine)
  template<class T>
  inline typename UnaryResult<T, FuncInvSine>::Elem_t operator()(const T& a) const
  {
    return (asin(a));
  }
};

struct FuncInvTangent
{
  EXPR_EMPTY_CONSTRUCTORS(FuncInvTangent)
  template<class T>
  inline typename UnaryResult<T, FuncInvTangent>::Elem_t operator()(const T& a) const
  {
    return (atan(a));
  }
};

struct FuncRoundUp
{
  EXPR_EMPTY_CONSTRUCTORS(FuncRoundUp)
  template<class T>
  inline typename UnaryResult<T, FuncRoundUp>::Elem_t operator()(const T& a) const
  {
    return (ceil(a));
  }
};

struct FuncCosine
{
  EXPR_EMPTY_CONSTRUCTORS(FuncCosine)
  template<class T>
  inline typename UnaryResult<T, FuncCosine>::Elem_t operator()(const T& a) const
  {
    return (cos(a));
  }
};

struct FuncHypCosine
{
  EXPR_EMPTY_CONSTRUCTORS(FuncHypCosine)
  template<class T>
  inline typename UnaryResult<T, FuncHypCosine>::Elem_t operator()(const T& a) const
  {
    return (cosh(a));
  }
};

struct FuncExpo
{
  EXPR_EMPTY_CONSTRUCTORS(FuncExpo)
  template<class T>
  inline typename UnaryResult<T, FuncExpo>::Elem_t operator()(const T& a) const
  {
    return (exp(a));
  }
};

struct FuncMagnitude
{
  EXPR_EMPTY_CONSTRUCTORS(FuncMagnitude)
  template<class T>
  inline typename UnaryResult<T, FuncMagnitude>::Elem_t operator()(const T& a) const
  {
    return (std::abs(a));
  }
};

struct FuncRoundDown
{
  EXPR_EMPTY_CONSTRUCTORS(FuncRoundDown)
  template<class T>
  inline typename UnaryResult<T, FuncRoundDown>::Elem_t operator()(const T& a) const
  {
    return (floor(a));
  }
};

struct FuncNatLog
{
  EXPR_EMPTY_CONSTRUCTORS(FuncNatLog)
  template<class T>
  inline typename UnaryResult<T, FuncNatLog>::Elem_t operator()(const T& a) const
  {
    return (log(a));
  }
};

struct FuncDecLog
{
  EXPR_EMPTY_CONSTRUCTORS(FuncDecLog)
  template<class T>
  inline typename UnaryResult<T, FuncDecLog>::Elem_t operator()(const T& a) const
  {
    return (log10(a));
  }
};

struct FuncSine
{
  EXPR_EMPTY_CONSTRUCTORS(FuncSine)
  template<class T>
  inline typename UnaryResult<T, FuncSine>::Elem_t operator()(const T& a) const
  {
    return (sin(a));
  }
};

struct FuncHypSine
{
  EXPR_EMPTY_CONSTRUCTORS(FuncHypSine)
  template<class T>
  inline typename UnaryResult<T, FuncHypSine>::Elem_t operator()(const T& a) const
  {
    return (sinh(a));
  }
};

struct FuncRoot
{
  EXPR_EMPTY_CONSTRUCTORS(FuncRoot)
  template<class T>
  inline typename UnaryResult<T, FuncRoot>::Elem_t operator()(const T& a) const
  {
    return (sqrt(a));
  }
};

struct FuncTangent
{
  EXPR_EMPTY_CONSTRUCTORS(FuncTangent)
  template<class T>
  inline typename UnaryResult<T, FuncTangent>::Elem_t operator()(const T& a) const
  {
    return (tan(a));
  }
};

struct FuncHypTangent
{
  EXPR_EMPTY_CONSTRUCTORS(FuncHypTangent)
  template<class T>
  inline typename UnaryResult<T, FuncHypTangent>::Elem_t operator()(const T& a) const
  {
    return (tanh(a));
  }
};

struct ActFlip
{
  EXPR_EMPTY_CONSTRUCTORS(ActFlip)
  template<class T>
  inline typename UnaryResult<T, ActFlip>::Elem_t operator()(const T& a) const
  {
    return (-a);
  }
};

struct ActKeep
{
  EXPR_EMPTY_CONSTRUCTORS(ActKeep)
  template<class T>
  inline typename UnaryResult<T, ActKeep>::Elem_t operator()(const T& a) const
  {
    return (+a);
  }
};

struct ActBitInvert
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitInvert)
  template<class T>
  inline typename UnaryResult<T, ActBitInvert>::Elem_t operator()(const T& a) const
  {
    return (~a);
  }
};

struct ActPassthrough
{
  EXPR_EMPTY_CONSTRUCTORS(ActPassthrough)
  template<class T>
  inline typename UnaryResult<T, ActPassthrough>::Elem_t operator()(const T& a) const
  {
    return (a);
  }
};

struct ActInvert
{
  EXPR_EMPTY_CONSTRUCTORS(ActInvert)
  template<class T>
  inline typename UnaryResult<T, ActInvert>::Elem_t operator()(const T& a) const
  {
    return (!a);
  }
};

template<class T>
struct UnaryResult<T, ActInvert>
{
  using Elem_t = bool;
};

template<class T1>
struct ActConvert
{
  EXPR_EMPTY_CONSTRUCTORS_TEMPLATE(ActConvert, T1)
  template<class T2>
  inline UnaryResult<T2, ActConvert<T1>> operator()(const T2& a) const
  {
    return T1(a);
  }
};

template<class T1, class T2>
struct UnaryResult<T2, ActConvert<T1>>
{
  using Elem_t = T1;
};

struct ActSum
{
  EXPR_EMPTY_CONSTRUCTORS(ActSum)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActSum>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a + b);
  }
};

struct ActDifference
{
  EXPR_EMPTY_CONSTRUCTORS(ActDifference)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActDifference>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a - b);
  }
};

struct ActProduct
{
  EXPR_EMPTY_CONSTRUCTORS(ActProduct)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActProduct>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a * b);
  }
};

struct ActRatio
{
  EXPR_EMPTY_CONSTRUCTORS(ActRatio)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActRatio>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a / b);
  }
};

struct ActRemainder
{
  EXPR_EMPTY_CONSTRUCTORS(ActRemainder)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActRemainder>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a % b);
  }
};

struct ActBitConj
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitConj)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBitConj>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a & b);
  }
};

struct ActBitDisj
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitDisj)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBitDisj>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a | b);
  }
};

struct ActBitMix
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitMix)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBitMix>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a ^ b);
  }
};

struct FuncScale2Pow
{
  EXPR_EMPTY_CONSTRUCTORS(FuncScale2Pow)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, FuncScale2Pow>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (ldexp(a, b));
  }
};

struct FuncPower
{
  EXPR_EMPTY_CONSTRUCTORS(FuncPower)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, FuncPower>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (pow(a, b));
  }
};

struct FuncRemainder
{
  EXPR_EMPTY_CONSTRUCTORS(FuncRemainder)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, FuncRemainder>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (fmod(a, b));
  }
};

struct FuncAngle2
{
  EXPR_EMPTY_CONSTRUCTORS(FuncAngle2)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, FuncAngle2>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (atan2(a, b));
  }
};

struct ActBelow
{
  EXPR_EMPTY_CONSTRUCTORS(ActBelow)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBelow>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a < b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActBelow>
{
  using Elem_t = bool;
};

struct ActAtMost
{
  EXPR_EMPTY_CONSTRUCTORS(ActAtMost)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActAtMost>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a <= b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActAtMost>
{
  using Elem_t = bool;
};

struct ActAbove
{
  EXPR_EMPTY_CONSTRUCTORS(ActAbove)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActAbove>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a > b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActAbove>
{
  using Elem_t = bool;
};

struct ActAtLeast
{
  EXPR_EMPTY_CONSTRUCTORS(ActAtLeast)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActAtLeast>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a >= b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActAtLeast>
{
  using Elem_t = bool;
};

struct ActEqual
{
  EXPR_EMPTY_CONSTRUCTORS(ActEqual)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActEqual>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a == b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActEqual>
{
  using Elem_t = bool;
};

struct ActDiffer
{
  EXPR_EMPTY_CONSTRUCTORS(ActDiffer)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActDiffer>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a != b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActDiffer>
{
  using Elem_t = bool;
};

struct ActConj
{
  EXPR_EMPTY_CONSTRUCTORS(ActConj)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActConj>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a && b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActConj>
{
  using Elem_t = bool;
};

struct ActAnyOf
{
  EXPR_EMPTY_CONSTRUCTORS(ActAnyOf)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActAnyOf>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a || b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActAnyOf>
{
  using Elem_t = bool;
};

struct ActShiftLeft
{
  EXPR_EMPTY_CONSTRUCTORS(ActShiftLeft)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActShiftLeft>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a << b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActShiftLeft>
{
  using Elem_t = T1;
};

struct ActShiftRight
{
  EXPR_EMPTY_CONSTRUCTORS(ActShiftRight)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActShiftRight>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (a >> b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActShiftRight>
{
  using Elem_t = T1;
};

struct ActSumInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActSumInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActSumInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) += b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActSumInto>
{
  using Elem_t = T1&;
};

struct ActDifferenceInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActDifferenceInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActDifferenceInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) -= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActDifferenceInto>
{
  using Elem_t = T1&;
};

struct ActProductInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActProductInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActProductInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) *= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActProductInto>
{
  using Elem_t = T1&;
};

struct ActRatioInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActRatioInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActRatioInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) /= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActRatioInto>
{
  using Elem_t = T1&;
};

struct ActRemainderInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActRemainderInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActRemainderInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) %= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActRemainderInto>
{
  using Elem_t = T1&;
};

struct ActBitDisjInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitDisjInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBitDisjInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) |= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActBitDisjInto>
{
  using Elem_t = T1&;
};

struct ActBitConjInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitConjInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBitConjInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) &= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActBitConjInto>
{
  using Elem_t = T1&;
};

struct ActBitMixInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActBitMixInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActBitMixInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) ^= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActBitMixInto>
{
  using Elem_t = T1&;
};

struct ActShiftLeftInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActShiftLeftInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActShiftLeftInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) <<= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActShiftLeftInto>
{
  using Elem_t = T1&;
};

struct ActShiftRightInto
{
  EXPR_EMPTY_CONSTRUCTORS(ActShiftRightInto)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActShiftRightInto>::Elem_t operator()(const T1& a, const T2& b) const
  {
    (const_cast<T1&>(a) >>= b);
    return const_cast<T1&>(a);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActShiftRightInto>
{
  using Elem_t = T1&;
};

struct ActStore
{
  EXPR_EMPTY_CONSTRUCTORS(ActStore)
  template<class T1, class T2>
  inline typename BinaryResult<T1, T2, ActStore>::Elem_t operator()(const T1& a, const T2& b) const
  {
    return (const_cast<T1&>(a) = b);
  }
};

template<class T1, class T2>
struct BinaryResult<T1, T2, ActStore>
{
  using Elem_t = T1&;
};

struct FuncSelect
{
  EXPR_EMPTY_CONSTRUCTORS(FuncSelect)
  template<class T1, class T2, class T3>
  inline typename TrinaryResult<T1, T2, T3, FuncSelect>::Elem_t operator()(T1& a, const T2& b, const T3& c) const
  {
    if (a)
      return b;
    else
      return c;
  }
};

}
#endif

