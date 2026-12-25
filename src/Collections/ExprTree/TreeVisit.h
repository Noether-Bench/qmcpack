
#ifndef EXPRTREE_TREEVISIT_H
#define EXPRTREE_TREEVISIT_H

namespace simlib
{



template<class Subtree, class VisitTag, class MergeTag>
struct TreeVisit
{
  using Elem_t = typename TermFunctor<Subtree, VisitTag>::Elem_t;
  inline static Elem_t apply(const Subtree& expr, const VisitTag& f, const MergeTag&)
  {
    return TermFunctor<Subtree, VisitTag>::apply(expr, f);
  }
};

template<class Subtree, class VisitTag, class MergeTag>
inline typename TreeVisit<Subtree, VisitTag, MergeTag>::Elem_t visitTree(const Subtree& e, const VisitTag& f, const MergeTag& c)
{
  return TreeVisit<Subtree, VisitTag, MergeTag>::apply(e, f, c);
}

template<class Op, class A, class VisitTag, class MergeTag>
struct TreeVisit<UnaryExpr<Op, A>, VisitTag, MergeTag>
{
  using ResultA_t = typename TreeVisit<A, VisitTag, MergeTag>::Elem_t;
  using Elem_t  = typename Merge1<ResultA_t, Op, MergeTag>::Elem_t;
  inline static Elem_t apply(const UnaryExpr<Op, A>& expr, const VisitTag& f, const MergeTag& c)
  {
    return Merge1<ResultA_t, Op, MergeTag>::combine(TreeVisit<A, VisitTag, MergeTag>::apply(expr.child(), f, c), expr.opTag(), c);
  }
};

template<class Op, class A, class B, class VisitTag, class MergeTag>
struct TreeVisit<BinaryExpr<Op, A, B>, VisitTag, MergeTag>
{
  using ResultA_t = typename TreeVisit<A, VisitTag, MergeTag>::Elem_t;
  using ResultB_t = typename TreeVisit<B, VisitTag, MergeTag>::Elem_t;
  using Elem_t  = typename Merge2<ResultA_t, ResultB_t, Op, MergeTag>::Elem_t;
  inline static Elem_t apply(const BinaryExpr<Op, A, B>& expr, const VisitTag& f, const MergeTag& c)
  {
    return Merge2<ResultA_t, ResultB_t, Op, MergeTag>::combine(TreeVisit<A, VisitTag, MergeTag>::apply(expr.left(), f, c),
                                                         TreeVisit<B, VisitTag, MergeTag>::apply(expr.right(), f, c),
                                                         expr.opTag(), c);
  }
};

template<class Op, class A, class B, class C, class VisitTag, class MergeTag>
struct TreeVisit<TrinaryExpr<Op, A, B, C>, VisitTag, MergeTag>
{
  using ResultA_t = typename TreeVisit<A, VisitTag, MergeTag>::Elem_t;
  using ResultB_t = typename TreeVisit<B, VisitTag, MergeTag>::Elem_t;
  using ResultC_t = typename TreeVisit<C, VisitTag, MergeTag>::Elem_t;
  using Elem_t  = typename Merge3<ResultA_t, ResultB_t, ResultC_t, Op, MergeTag>::Elem_t;
  inline static Elem_t apply(const TrinaryExpr<Op, A, B, C>& expr, const VisitTag& f, const MergeTag& c)
  {
    return Merge3<ResultA_t, ResultB_t, ResultC_t, Op, MergeTag>::combine(TreeVisit<A, VisitTag, MergeTag>::apply(expr.left(), f, c),
                                                                  TreeVisit<B, VisitTag, MergeTag>::apply(expr.middle(), f, c),
                                                                  TreeVisit<C, VisitTag, MergeTag>::apply(expr.right(), f, c),
                                                                  expr.opTag(), c);
  }
};

#ifndef EXPRTREE_USER_HANDLE

template<class T>
class ExprHandle;

template<class T, class VisitTag, class MergeTag>
struct TreeVisit<ExprHandle<T>, VisitTag, MergeTag>
{
  using Elem_t = typename TreeVisit<T, VisitTag, MergeTag>::Elem_t;
  inline static Elem_t apply(const ExprHandle<T>& expr, const VisitTag& f, const MergeTag& c)
  {
    return TreeVisit<T, VisitTag, MergeTag>::apply(expr.expression(), f, c);
  }
};

#endif

template<class T>
struct BorrowedLeaf;

template<class T, class VisitTag, class MergeTag>
struct TreeVisit<BorrowedLeaf<T>, VisitTag, MergeTag>
{
  using Elem_t = typename TreeVisit<T, VisitTag, MergeTag>::Elem_t;
  inline static Elem_t apply(const BorrowedLeaf<T>& ref, const VisitTag& f, const MergeTag& c)
  {
    return TreeVisit<T, VisitTag, MergeTag>::apply(ref.reference(), f, c);
  }
};

}

#endif

