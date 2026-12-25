
#ifndef EXPRTREE_LEAFFUNCTORS_H
#define EXPRTREE_LEAFFUNCTORS_H



#include <iterator>

namespace simlib
{

template<class LeafNode, class LeafAction>
struct TermFunctor
{};




struct IndexLeaf1
{
  int index1_m;
  inline IndexLeaf1(int i1) : index1_m(i1) {}
  inline int valBuf() const { return index1_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf1>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf1&) { return s.value(); }
};


struct IndexLeaf2
{
  int index1_m, index2_m;
  inline IndexLeaf2(int i1, int i2) : index1_m(i1), index2_m(i2) {}
  inline int valBuf() const { return index1_m; }
  inline int second_index() const { return index2_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf2>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf2&) { return s.value(); }
};


struct IndexLeaf3
{
  int index1_m, index2_m, index3_m;
  inline IndexLeaf3(int i1, int i2, int i3) : index1_m(i1), index2_m(i2), index3_m(i3) {}
  inline int getIndex3() const { return index3_m; }
  inline int valBuf() const { return index1_m; }
  inline int second_index() const { return index2_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf3>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf3&) { return s.value(); }
};


struct IndexLeaf4
{
  int index1_m, index2_m, index3_m, index4_m;
  inline IndexLeaf4(int i1, int i2, int i3, int i4) : index1_m(i1), index2_m(i2), index3_m(i3), index4_m(i4) {}
  inline int getIndex3() const { return index3_m; }
  inline int getIndex4() const { return index4_m; }
  inline int valBuf() const { return index1_m; }
  inline int second_index() const { return index2_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf4>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf4&) { return s.value(); }
};


struct IndexLeaf5
{
  int index1_m, index2_m, index3_m, index4_m, index5_m;
  inline IndexLeaf5(int i1, int i2, int i3, int i4, int i5) : index1_m(i1), index2_m(i2), index3_m(i3), index4_m(i4), index5_m(i5) {}
  inline int getIndex3() const { return index3_m; }
  inline int getIndex4() const { return index4_m; }
  inline int getIndex5() const { return index5_m; }
  inline int valBuf() const { return index1_m; }
  inline int second_index() const { return index2_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf5>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf5&) { return s.value(); }
};


struct IndexLeaf6
{
  int index1_m, index2_m, index3_m, index4_m, index5_m, index6_m;
  inline IndexLeaf6(int i1, int i2, int i3, int i4, int i5, int i6)
      : index1_m(i1), index2_m(i2), index3_m(i3), index4_m(i4), index5_m(i5), index6_m(i6)
  {}
  inline int getIndex3() const { return index3_m; }
  inline int getIndex4() const { return index4_m; }
  inline int getIndex5() const { return index5_m; }
  inline int getIndex6() const { return index6_m; }
  inline int valBuf() const { return index1_m; }
  inline int second_index() const { return index2_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf6>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf6&) { return s.value(); }
};


struct IndexLeaf7
{
  int index1_m, index2_m, index3_m, index4_m, index5_m, index6_m, index7_m;
  inline IndexLeaf7(int i1, int i2, int i3, int i4, int i5, int i6, int i7)
      : index1_m(i1), index2_m(i2), index3_m(i3), index4_m(i4), index5_m(i5), index6_m(i6), index7_m(i7)
  {}
  inline int getIndex3() const { return index3_m; }
  inline int getIndex4() const { return index4_m; }
  inline int getIndex5() const { return index5_m; }
  inline int getIndex6() const { return index6_m; }
  inline int getIndex7() const { return index7_m; }
  inline int valBuf() const { return index1_m; }
  inline int second_index() const { return index2_m; }
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, IndexLeaf7>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const IndexLeaf7&) { return s.value(); }
};



struct StepUpLeaf
{};

template<class T>
struct TermFunctor<T, StepUpLeaf>
{
  using Elem_t = int;
  inline static Elem_t apply(const T& cl, const StepUpLeaf&)
  {
    T& l = const_cast<T&>(cl);
    ++l;
    return 0;
  }
};


template<class T>
struct TermFunctor<ConstantLeaf<T>, StepUpLeaf>
{
  using Elem_t = int;
  inline static Elem_t apply(const ConstantLeaf<T>&, const StepUpLeaf&) { return 0; }
};



struct StepDownLeaf
{};

template<class T>
struct TermFunctor<T, StepDownLeaf>
{
  using Elem_t = int;
  inline static Elem_t apply(const T& cl, const StepDownLeaf&)
  {
    T& l = const_cast<T&>(cl);
    --l;
    return 0;
  }
};


template<class T>
struct TermFunctor<ConstantLeaf<T>, StepDownLeaf>
{
  using Elem_t = int;
  inline static Elem_t apply(const ConstantLeaf<T>&, const StepDownLeaf&) { return 0; }
};


struct FetchLeaf
{};

template<class SeqCursor>
struct TermFunctor<SeqCursor, FetchLeaf>
{
  using Elem_t = typename std::iterator_traits<SeqCursor>::value_type;
  inline static Elem_t apply(const SeqCursor& i, const FetchLeaf&) { return *i; }
};


template<class T>
struct TermFunctor<ConstantLeaf<T>, FetchLeaf>
{
  using Elem_t = T;
  inline static const Elem_t& apply(const ConstantLeaf<T>& s, const FetchLeaf&) { return s.value(); }
};

}

#endif

