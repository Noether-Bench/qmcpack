
#ifndef EXPRTREE_MERGERS_H
#define EXPRTREE_MERGERS_H

namespace simlib
{


template<class A, class Op, class Tag>
struct Merge1
{
  using Elem_t = A;
  inline static Elem_t combine(const A& a, const Op&, const Tag&) { return a; }
};

template<class A, class B, class Op, class Tag>
struct Merge2
{
};

template<class A, class B, class C, class Op, class Tag>
struct Merge3
{
  using Partial1_t = typename Merge2<A, B, Op, Tag>::Elem_t;
  using Elem_t  = typename Merge2<Partial1_t, C, Op, Tag>::Elem_t;
  inline static Elem_t combine(const A& a, const B& b, const C& c, const Op& op, const Tag& t)
  {
    return Merge2<Partial1_t, C, Op, Tag>::combine(Merge2<A, B, Op, Tag>::combine(a, b, op, t), c, op, t);
  }
};


struct TreeMerge
{
  EXPR_EMPTY_CONSTRUCTORS(TreeMerge)
};

template<class A, class Op>
struct Merge1<A, Op, TreeMerge>
{
  using Elem_t = UnaryExpr<Op, A>;
  inline static Elem_t combine(const A& a, const Op& op, const TreeMerge& t) { return Elem_t(op, a); }
};

template<class A, class B, class Op>
struct Merge2<A, B, Op, TreeMerge>
{
  using Elem_t = BinaryExpr<Op, A, B>;
  inline static Elem_t combine(const A& a, const B& b, const Op& op, const TreeMerge& t) { return Elem_t(op, a, b); }
};

template<class A, class B, class C, class Op>
struct Merge3<A, B, C, Op, TreeMerge>
{
  using Elem_t = TrinaryExpr<Op, A, B, C>;
  inline static Elem_t combine(const A& a, const B& b, const C& c, const Op& op, const TreeMerge& t)
  {
    return Elem_t(op, a, b, c);
  }
};



struct ActMerge
{
  EXPR_EMPTY_CONSTRUCTORS(ActMerge)
};

template<class A, class Op>
struct Merge1<A, Op, ActMerge>
{
  using Elem_t = typename UnaryResult<A, Op>::Elem_t;
  inline static Elem_t combine(A a, Op op, ActMerge) { return op(a); }
};

template<class A, class B, class Op>
struct Merge2<A, B, Op, ActMerge>
{
  using Elem_t = typename BinaryResult<A, B, Op>::Elem_t;
  inline static Elem_t combine(A a, B b, Op op, ActMerge) { return op(a, b); }
};

template<class A, class B, class C, class Op>
struct Merge3<A, B, C, Op, ActMerge>
{
  using Elem_t = typename TrinaryResult<A, B, C, Op>::Elem_t;
  inline static Elem_t combine(A a, B b, C c, Op op, ActMerge) { return op(a, b, c); }
};



struct AndMerge
{
  EXPR_EMPTY_CONSTRUCTORS(AndMerge)
};

template<class Op>
struct Merge2<bool, bool, Op, AndMerge>
{
  using Elem_t = bool;
  inline static Elem_t combine(bool a, bool b, Op, AndMerge) { return (a && b); }
};



struct OrMerge
{
  EXPR_EMPTY_CONSTRUCTORS(OrMerge)
};

template<class Op>
struct Merge2<bool, bool, Op, OrMerge>
{
  using Elem_t = bool;
  inline static Elem_t combine(bool a, bool b, Op, OrMerge) { return (a || b); }
};



struct NullMerge
{
  EXPR_EMPTY_CONSTRUCTORS(NullMerge)
};

template<class Op>
struct Merge2<int, int, Op, NullMerge>
{
  using Elem_t = int;
  inline static Elem_t combine(int, int, Op, NullMerge) { return 0; }
};



struct SumMerge
{
  EXPR_EMPTY_CONSTRUCTORS(SumMerge)
};

template<class Op>
struct Merge2<int, int, Op, SumMerge>
{
  using Elem_t = int;
  inline static Elem_t combine(int a, int b, Op, SumMerge) { return a + b; }
};


}
#endif

