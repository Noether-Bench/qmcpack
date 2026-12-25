
#ifndef CORE_EXPR_TABLE2D_H
#define CORE_EXPR_TABLE2D_H

#include <cstdlib>
#include <type_traits>
#include <iostream>
#include "ExprTree/ExprTree.h"
#include "CoreVector.h"

namespace simlib
{
template<class T, typename MemPolicy = std::allocator<T>>
class Table2D
{
public:
  using Elem_t      = T;
  using value_type  = T;
  using Collection_t = Vector<T, MemPolicy>;
  using size_type   = typename Collection_t::size_type;
  using iterator    = typename Collection_t::iterator;
  using Self_t      = Table2D<T, MemPolicy>;
  using MemPolicy_t     = MemPolicy;

  Table2D() : D1(0), D2(0) {}

  Table2D(size_type n)
  {
    resize(n, n);
  }

  Table2D(size_type n, size_type m)
  {
    resize(n, m);
  }

  inline Table2D(T* ref, size_type n, size_type m) : D1(n), D2(m), X(ref, n * m) {}

  template<typename COLLECTION>
  Table2D(const COLLECTION& other, T* ref, size_type n, size_type m) : D1(n), D2(m), X(other, ref, n * m)
  {}

  Table2D(const Self_t& rhs)
  {
    resize(rhs.D1, rhs.D2);
    if (mc_allocator_traits<MemPolicy>::host_visible)
      assign(*this, rhs);
  }

  ~Table2D() {}

  inline size_type size() const { return X.size(); }
  inline size_type rows() const { return D1; }
  inline size_type cols() const { return D2; }
  inline size_type first_dim_size() const { return D1; }
  inline size_type second_dim_size() const { return D2; }
  inline size_type size(int i) const { return (i == 0) ? D1 : D2; }
  inline size_type extent(int i) const { return (i == 0) ? D1 : D2; }


  inline typename Collection_t::iterator begin() { return X.begin(); }
  inline typename Collection_t::iterator end() { return X.end(); }
  inline typename Collection_t::const_iterator begin() const { return X.begin(); }
  inline typename Collection_t::const_iterator end() const { return X.end(); }

  inline typename Collection_t::iterator begin(int i) { return X.begin() + i * D2; }
  inline typename Collection_t::const_iterator begin(int i) const { return X.begin() + i * D2; }

  inline void resize(size_type n, size_type m)
  {
    static_assert(std::is_same<value_type, typename MemPolicy::value_type>::value,
                  "Table2D and MemPolicy data types must agree!");
    D1 = n;
    D2 = m;
    X.resize(n * m);
  }

  inline void free()
  {
    D1 = D2 = 0;
    X.free();
  }

  inline void attachExternal(T* ref, size_type n, size_type m)
  {
    D1 = n;
    D2 = m;
    X.attachExternal(ref, n * m);
  }

  template<typename COLLECTION>
  inline void attachExternal(const COLLECTION& other, T* ref, size_type n, size_type m)
  {
    D1 = n;
    D2 = m;
    X.attachExternal(other, ref, n * m);
  }

  inline bool isExternal() const { return X.isExternal(); }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void add(size_type n)
  {
    X.insert(X.end(), n * D2, T());
    D1 += n;
  }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void copy(const Self_t& rhs)
  {
    resize(rhs.D1, rhs.D2);
    assign(*this, rhs);
  }

  template<class ELEM_FROM, typename MEMPOLICY_FROM>
  void assignTopLeft(const Table2D<ELEM_FROM, MEMPOLICY_FROM>& from)
  {
    auto& self_ref       = *this;
    const size_type cols = std::min(self_ref.cols(), from.cols());
    const size_type rows = std::min(self_ref.rows(), from.rows());
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < cols; ++j)
        self_ref(i, j) = from(i, j);
  }

  inline Self_t& operator=(const Self_t& rhs)
  {
    resize(rhs.D1, rhs.D2);
    if (mc_allocator_traits<MemPolicy>::host_visible)
      assign(*this, rhs);
    return *this;
  }

  template<typename OtherElem,
           typename = std::enable_if_t<sizeof(Self_t::value_type) >= sizeof(typename Table2D<OtherElem>::value_type), void>>
  Self_t& operator=(const Table2D<OtherElem>& rhs)
  {
    static_assert(mc_allocator_traits<MemPolicy_t>::host_visible &&
                  mc_allocator_traits<typename Table2D<OtherElem>::MemPolicy_t>::host_visible);
    resize(rhs.first_dim_size(), rhs.second_dim_size());
    assign(*this, rhs);
    return *this;
  }

  template<class RHS, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  Self_t& operator=(const RHS& rhs)
  { return assign(*this, rhs); }

  inline value_type* data() { return X.data(); }

  inline const value_type* data() const { return X.data(); }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline value_type* offload_pointer()
  { return X.offload_pointer(); }
  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline const value_type* offload_pointer() const
  { return X.offload_pointer(); }

  inline const Elem_t* data(size_type i) const { return X.data() + i * D2; }

  inline Elem_t* data(size_type i) { return X.data() + i * D2; }

  inline value_type* head_ptr() { return X.data(); }

  inline const value_type* head_ptr() const { return X.data(); }

  inline value_type* tail_ptr() { return X.data() + X.size(); }

  inline const Elem_t* tail_ptr() const { return X.data() + X.size(); }


  inline typename Collection_t::const_iterator operator[](size_type i) const { return X.begin() + i * D2; }

  inline typename Collection_t::iterator operator[](size_type i) { return X.begin() + i * D2; }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Elem_t& operator()(size_type i)
  { return X[i]; }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Elem_t operator()(size_type i) const
  { return X[i]; }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Elem_t& operator()(size_type i, size_type j)
  { return X[i * D2 + j]; }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline const Elem_t& operator()(size_type i, size_type j) const
  { return X[i * D2 + j]; }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void exchange_rows(int r1, int r2)
  {
    for (int col = 0; col < D2; col++)
    {
      Elem_t tmp       = (*this)(r1, col);
      (*this)(r1, col) = (*this)(r2, col);
      (*this)(r2, col) = tmp;
    }
  }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void exchange_columns(int c1, int c2)
  {
    for (int row = 0; row < D1; row++)
    {
      Elem_t tmp       = (*this)(row, c1);
      (*this)(row, c1) = (*this)(row, c2);
      (*this)(row, c2) = tmp;
    }
  }

  template<class IT, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void setRow(IT first, size_type i)
  { std::copy(first, first + D2, X.begin() + i * D2); }

  template<class IT, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void setColumn(IT first, size_type j)
  {
    typename Collection_t::iterator ii(X.begin() + j);
    for (int i = 0; i < D1; i++, ii += D2)
      *ii = *first++;
  }

  template<class IT, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void addToColumn(IT first, size_type j)
  {
    typename Collection_t::iterator ii(X.begin() + j);
    for (int i = 0; i < D1; i++, ii += D2)
      *ii += *first++;
  }

  template<class T1, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void add(const T1* sub, size_type d1, size_type d2, size_type i0, size_type j0)
  {
    int ii = 0;
    for (int i = 0; i < d1; i++)
    {
      int kk = (i0 + i) * D2 + j0;
      for (int j = 0; j < d2; j++)
      {
        X[kk++] += sub[ii++];
      }
    }
  }

  template<class T1, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void add(const T1* sub, size_type d1, size_type d2, size_type i0, size_type j0, const T& phi)
  {
    size_type ii = 0;
    for (size_type i = 0; i < d1; i++)
    {
      int kk = (i0 + i) * D2 + j0;
      for (size_type j = 0; j < d2; j++)
      {
        X[kk++] += phi * sub[ii++];
      }
    }
  }

  template<class SubBlock_t, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void add(const SubBlock_t& sub, unsigned int i0, unsigned int j0)
  {
    size_type ii = 0;
    for (size_type i = 0; i < sub.rows(); i++)
    {
      int kk = (i0 + i) * D2 + j0;
      for (size_type j = 0; j < sub.cols(); j++)
      {
        X[kk++] += sub(ii++);
      }
    }
  }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline void add(const Self_t& sub, unsigned int i0, unsigned int j0)
  {
    size_type ii = 0;
    for (size_type i = 0; i < sub.rows(); i++)
    {
      int kk = (i0 + i) * D2 + j0;
      for (size_type j = 0; j < sub.cols(); j++)
      {
        X[kk++] += sub[ii++];
      }
    }
  }

  template<class Msg, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Msg& putIntoMessage(Msg& m)
  {
    m.packInto(X.data(), D1 * D2);
    return m;
  }

  template<class Msg, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Msg& getFromMessage(Msg& m)
  {
    m.unpackFrom(X.data(), D1 * D2);
    return m;
  }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void syncToDevice(size_type size = 0, std::ptrdiff_t offset = 0)
  { X.syncToDevice(size, offset); }
  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void syncFromDevice(size_type size = 0, std::ptrdiff_t offset = 0)
  { X.syncFromDevice(size, offset); }

protected:
  size_type D1, D2;
  Collection_t X;
};

template<class T, class MemPolicy>
bool operator==(const Table2D<T, MemPolicy>& lhs, const Table2D<T, MemPolicy>& rhs)
{
  static_assert(mc_allocator_traits<MemPolicy>::host_visible, "operator== requires host accessible Vector.");
  if (lhs.size() == rhs.size())
  {
    for (int i = 0; i < rhs.size(); i++)
      if (lhs(i) != rhs(i))
        return false;
    return true;
  }
  else
    return false;
}

template<class T, class MemPolicy>
bool operator!=(const Table2D<T, MemPolicy>& lhs, const Table2D<T, MemPolicy>& rhs)
{
  static_assert(mc_allocator_traits<MemPolicy>::host_visible, "operator== requires host accessible Vector.");
  return !(lhs == rhs);
}


template<class T, typename MemPolicy>
std::ostream& operator<<(std::ostream& out, const Table2D<T, MemPolicy>& rhs)
{
  using size_type = typename Table2D<T, MemPolicy>::size_type;
  size_type ii    = 0;
  for (size_type i = 0; i < rhs.rows(); i++)
  {
    for (size_type j = 0; j < rhs.cols(); j++)
      out << rhs(ii++) << " ";
    out << std::endl;
  }
  return out;
}


template<class T, typename MemPolicy>
std::istream& operator>>(std::istream& is, Table2D<T, MemPolicy>& rhs)
{
  using size_type = typename Table2D<T, MemPolicy>::size_type;
  for (size_type i = 0; i < rhs.size(); i++)
  {
    is >> rhs(i++);
  }
  return is;
}
template<class T, typename MemPolicy>
struct TermFactory<Table2D<T, MemPolicy>>
{
  using Term_t = BorrowedLeaf<Table2D<T, MemPolicy>>;
  inline static Term_t to_leaf(const Table2D<T, MemPolicy>& a) { return Term_t(a); }
};

class SizeTerm2
{
public:
  using size_type = int;

  SizeTerm2(size_type s, size_type p) : first_extent(s), second_extent(p) {}
  SizeTerm2(const SizeTerm2& src_copy) : first_extent(src_copy.first_extent), second_extent(src_copy.second_extent) {}

  bool operator()(size_type s, size_type p) const { return ((first_extent == s) && (second_extent == p)); }

private:
  size_type first_extent, second_extent;
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, SizeTerm2>
{
  using Elem_t = bool;
  inline static bool apply(const ConstantLeaf<T>&, const SizeTerm2&)
  {
    return true;
  }
};

template<class T, typename MemPolicy>
struct TermFunctor<Table2D<T, MemPolicy>, SizeTerm2>
{
  using Elem_t = bool;
  inline static bool apply(const Table2D<T, MemPolicy>& v, const SizeTerm2& s) { return s(v.rows(), v.cols()); }
};

template<class T, typename MemPolicy>
struct TermFunctor<Table2D<T, MemPolicy>, IndexLeaf2>
{
  using Elem_t = T;
  inline static Elem_t apply(const Table2D<T, MemPolicy>& mat, const IndexLeaf2& f) { return mat(f.valBuf(), f.second_index()); }
};


template<class T, typename MemPolicy, class Op, class RHS>
inline void tally_walker_energies(Table2D<T, MemPolicy>& lhs, const Op& op, const ExprHandle<RHS>& rhs)
{
  if (visitTree(rhs, SizeTerm2(lhs.rows(), lhs.cols()), AndMerge()))
  {
    for (int i = 0; i < lhs.rows(); ++i)
    {
      for (int j = 0; j < lhs.cols(); ++j)
      {
        op(lhs(i, j), visitTree(rhs, IndexLeaf2(i, j), ActMerge()));
      }
    }
  }
  else
  {
    throw std::runtime_error("Error in tally_walker_energies: LHS and RHS don't conform in CoreMatrix.");
  }
}
}

#include "CoreContainers/CoreTable2DOperators.h"

#endif
