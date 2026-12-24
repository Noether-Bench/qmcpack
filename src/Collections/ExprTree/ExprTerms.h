
#ifndef EXPR_TERMS_H
#define EXPR_TERMS_H

namespace simlib
{


template<class T>
struct BorrowedLeaf
{

  using Elem_t = T;


  inline BorrowedLeaf(const T& reference) : borrowed_value_m(reference) {}


  inline BorrowedLeaf(const BorrowedLeaf<T>& src_copy) : borrowed_value_m(src_copy.reference()) {}


  inline const T& reference() const { return borrowed_value_m; }


  operator const T&() const { return borrowed_value_m; }
  operator T&() const { return const_cast<T&>(borrowed_value_m); }

  const T& borrowed_value_m;
};


template<class T>
struct LeafAccessor
{
  using Result_t = const T&;
  using Elem_t   = T;
  static inline Result_t apply(const T& a) { return a; }
};

template<class T>
struct LeafAccessor<BorrowedLeaf<T>>
{
  using Result_t = const T&;
  using Elem_t   = T;
  static inline Result_t apply(const BorrowedLeaf<T>& a) { return a.reference(); }
};


template<class Op, class Operand>
class UnaryExpr
{
public:

  inline UnaryExpr(const Op& o, const Operand& c) : functor_m(o), operand_m(c) {}


  inline UnaryExpr(const Operand& c) : operand_m(c) {}


  inline UnaryExpr(const UnaryExpr<Op, Operand>& t) : functor_m(t.opTag()), operand_m(t.child()) {}


  template<class OtherOperand>
  inline UnaryExpr(const UnaryExpr<Op, OtherOperand>& t) : functor_m(t.opTag()), operand_m(t.child())
  {}


  template<class OtherOperand, class Arg>
  inline UnaryExpr(const UnaryExpr<Op, OtherOperand>& t, const Arg& a) : functor_m(t.opTag()), operand_m(t.child(), a)
  {}


  template<class OtherOperand, class Arg1, class Arg2>
  inline UnaryExpr(const UnaryExpr<Op, OtherOperand>& t, const Arg1& a1, const Arg2& a2)
      : functor_m(t.opTag()), operand_m(t.child(), a1, a2)
  {}


  inline const Op& opTag() const { return functor_m; }


  inline typename LeafAccessor<Operand>::Result_t child() const { return LeafAccessor<Operand>::apply(operand_m); }

private:
  Op functor_m;
  Operand operand_m;
};



template<class Op, class LhsOperand, class RhsOperand>
class BinaryExpr
{
public:

  inline BinaryExpr(const Op& o, const LhsOperand& l, const RhsOperand& r) : functor_m(o), lhs_operand_m(l), rhs_operand_m(r) {}


  inline BinaryExpr(const LhsOperand& l, const RhsOperand& r) : lhs_operand_m(l), rhs_operand_m(r) {}


  inline BinaryExpr(const BinaryExpr<Op, LhsOperand, RhsOperand>& t) : functor_m(t.opTag()), lhs_operand_m(t.left()), rhs_operand_m(t.right()) {}


  template<class OtherLhsOperand, class OtherRhsOperand>
  inline BinaryExpr(const BinaryExpr<Op, OtherLhsOperand, OtherRhsOperand>& t)
      : functor_m(t.opTag()), lhs_operand_m(t.left()), rhs_operand_m(t.right())
  {}


  template<class OtherLhsOperand, class OtherRhsOperand, class Arg>
  inline BinaryExpr(const BinaryExpr<Op, OtherLhsOperand, OtherRhsOperand>& t, const Arg& a)
      : functor_m(t.opTag()), lhs_operand_m(t.left(), a), rhs_operand_m(t.right(), a)
  {}


  template<class OtherLhsOperand, class OtherRhsOperand, class Arg1, class Arg2>
  inline BinaryExpr(const BinaryExpr<Op, OtherLhsOperand, OtherRhsOperand>& t, const Arg1& a1, const Arg2& a2)
      : functor_m(t.opTag()), lhs_operand_m(t.left(), a1, a2), rhs_operand_m(t.right(), a1, a2)
  {}


  inline const Op& opTag() const { return functor_m; }


  inline typename LeafAccessor<LhsOperand>::Result_t left() const { return LeafAccessor<LhsOperand>::apply(lhs_operand_m); }


  inline typename LeafAccessor<RhsOperand>::Result_t right() const { return LeafAccessor<RhsOperand>::apply(rhs_operand_m); }

private:

  Op functor_m;
  LhsOperand lhs_operand_m;
  RhsOperand rhs_operand_m;
};



template<class Op, class LhsOperand, class MidOperand, class RhsOperand>
class TrinaryExpr
{
public:

  inline TrinaryExpr(const Op& o, const LhsOperand& l, const MidOperand& m, const RhsOperand& r)
      : functor_m(o), lhs_operand_m(l), mid_operand_m(m), rhs_operand_m(r)
  {}


  inline TrinaryExpr(const LhsOperand& l, const MidOperand& m, const RhsOperand& r) : lhs_operand_m(l), mid_operand_m(m), rhs_operand_m(r) {}


  inline TrinaryExpr(const TrinaryExpr<Op, LhsOperand, MidOperand, RhsOperand>& t)
      : functor_m(t.opTag()), lhs_operand_m(t.left()), mid_operand_m(t.middle()), rhs_operand_m(t.right())
  {}


  template<class OtherLhsOperand, class OtherMidOperand, class OtherRhsOperand>
  inline TrinaryExpr(const TrinaryExpr<Op, OtherLhsOperand, OtherMidOperand, OtherRhsOperand>& t)
      : functor_m(t.opTag()), lhs_operand_m(t.left()), mid_operand_m(t.middle()), rhs_operand_m(t.right())
  {}


  template<class OtherLhsOperand, class OtherMidOperand, class OtherRhsOperand, class Arg>
  inline TrinaryExpr(const TrinaryExpr<Op, OtherLhsOperand, OtherMidOperand, OtherRhsOperand>& t, const Arg& a)
      : functor_m(t.opTag()), lhs_operand_m(t.left(), a), mid_operand_m(t.middle(), a), rhs_operand_m(t.right(), a)
  {}


  template<class OtherLhsOperand, class OtherMidOperand, class OtherRhsOperand, class Arg1, class Arg2>
  inline TrinaryExpr(const TrinaryExpr<Op, OtherLhsOperand, OtherMidOperand, OtherRhsOperand>& t, const Arg1& a1, const Arg2& a2)
      : functor_m(t.opTag()), lhs_operand_m(t.left(), a1, a2), mid_operand_m(t.middle(), a1, a2), rhs_operand_m(t.right(), a1, a2)
  {}


  inline const Op& opTag() const { return functor_m; }


  inline typename LeafAccessor<LhsOperand>::Result_t left() const { return LeafAccessor<LhsOperand>::apply(lhs_operand_m); }


  inline typename LeafAccessor<RhsOperand>::Result_t right() const { return LeafAccessor<RhsOperand>::apply(rhs_operand_m); }


  inline typename LeafAccessor<MidOperand>::Result_t middle() const { return LeafAccessor<MidOperand>::apply(mid_operand_m); }

private:

  Op functor_m;
  LhsOperand lhs_operand_m;
  MidOperand mid_operand_m;
  RhsOperand rhs_operand_m;
};

}
#endif

