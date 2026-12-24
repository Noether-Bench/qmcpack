

#ifndef CORE_VECTOR_H
#define CORE_VECTOR_H
#include <algorithm>
#include <vector>
#include <iostream>
#include <type_traits>
#include <stdexcept>
#include "ExprTree/ExprTree.h"
#include "PortableShared/allocator_traits.hpp"

namespace simlib
{
template<class T, typename MemPolicy = std::allocator<T>>
class Vector
{
public:
  using Elem_t         = T;
  using value_type     = T;
  using iterator       = T*;
  using const_iterator = const T*;
  using size_type      = typename MemPolicy::size_type;
  using Self_t         = Vector<T, MemPolicy>;

  explicit inline Vector(size_type n = 0, Elem_t val = Elem_t()) : numUsed(n)
  {
    if (n)
    {
      reallocate(n);
      init_fill_elems(X, n, val);
    }
  }

  explicit inline Vector(T* ref, size_type n) : numUsed(n), X(ref) {}

  Vector(const Vector& rhs) : numUsed(rhs.numUsed)
  {
    if (numUsed)
    {
      reallocate(rhs.size());
      init_copy_elems(rhs.data(), rhs.size(), X);
    }
  }

  template<typename COLLECTION>
  Vector(const COLLECTION& from, T* ref, size_type n) : numUsed(n), X(ref)
  { mc_allocator_traits<MemPolicy>::attachExternal(from.memPolicy, memPolicy, ref - from.data()); }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  Vector(std::initializer_list<T> ts)
  {
    if (ts.size())
    {
      reallocate(ts.size());
      init_copy_elems(std::data(ts), ts.size(), X);
    }
  }

  inline Vector& operator=(const Vector& rhs)
  {
    if (this == &rhs)
      return *this;
    if (numUsed != rhs.numUsed)
      resize(rhs.numUsed);
    if (mc_allocator_traits<MemPolicy>::host_visible)
      std::copy_n(rhs.data(), numUsed, X);
    else
      mc_allocator_traits<MemPolicy>::fill_n(X, numUsed, T());
    return *this;
  }

  template<typename T1, typename C1, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Vector& operator=(const Vector<T1, C1>& rhs)
  {
    if (std::is_convertible<T1, T>::value)
    {
      if (numUsed != rhs.numUsed)
        resize(rhs.numUsed);
      std::copy_n(rhs.data(), numUsed, X);
    }
    return *this;
  }

  template<class RHS, typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Vector& operator=(const RHS& rhs)
  {
    assign(*this, rhs);
    return *this;
  }

  virtual ~Vector() { free(); }

  inline bool isExternal() const { return numUsed > 0 && numReserved == 0; }

  inline void attachExternal(T* ref, size_type n)
  {
    if (numReserved)
      throw std::runtime_error("Pointer attaching is not permitted on Vector with allocated memory.");
    numUsed     = n;
    numReserved = 0;
    X          = ref;
  }

  template<typename COLLECTION>
  inline void attachExternal(const COLLECTION& other, T* ref, size_type n)
  {
    if (numReserved)
      throw std::runtime_error("Pointer attaching is not permitted on Vector with allocated memory.");
    numUsed     = n;
    numReserved = 0;
    X          = ref;
    mc_allocator_traits<MemPolicy>::attachExternal(other.memPolicy, memPolicy, ref - other.data());
  }

  inline void resize(size_type n, Elem_t val = Elem_t())
  {
    static_assert(std::is_same<value_type, typename MemPolicy::value_type>::value,
                  "Vector and MemPolicy data types must agree!");
    if (numUsed > numReserved)
      throw std::runtime_error("Resize not permitted on Vector constructed by initialized memory.");

    if (n > numReserved)
    {
      if (numUsed)
        dispose_elems(X, numUsed);
      reallocate(n);
      init_fill_elems(X, n, val);
    }
    else
    {
      if (n > numUsed)
        init_fill_elems(X + numUsed, n - numUsed, val);
      if (n < numUsed)
        dispose_elems(X + n, numUsed - n);
      numUsed = n;
    }
  }

  inline void clear() { numUsed = 0; }

  inline size_type size() const { return numUsed; }

  inline void zero() { mc_allocator_traits<MemPolicy>::fill_n(X, numReserved, T()); }

  inline void free()
  {
    if (numReserved)
    {
      if (numUsed)
        dispose_elems(X, numUsed);
      memPolicy.deallocate(X, numReserved);
    }
    numUsed     = 0;
    numReserved = 0;
    X          = nullptr;
  }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline Elem_t& operator[](size_type i)
  { return X[i]; }

  template<typename Allocator = MemPolicy, typename = IsHostAccessible<Allocator>>
  inline const Elem_t& operator[](size_type i) const
  { return X[i]; }

  inline iterator begin() { return X; }

  inline const_iterator begin() const { return X; }

  inline iterator end() { return X + numUsed; }

  inline const_iterator end() const { return X + numUsed; }

  inline value_type* data() { return X; }

  inline const value_type* data() const { return X; }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline value_type* offload_pointer()
  { return memPolicy.get_device_addr(); }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  inline const value_type* offload_pointer() const
  { return memPolicy.get_device_addr(); }

  inline value_type* head_ptr() { return X; }

  inline const value_type* head_ptr() const { return X; }

  inline value_type* tail_ptr() { return X + numUsed; }

  inline const value_type* tail_ptr() const { return X + numUsed; }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void syncToDevice(size_type size = 0, std::ptrdiff_t offset = 0)
  {
    if (size == 0)
      mc_allocator_traits<MemPolicy>::syncToDevice(memPolicy, X, numUsed);
    else
      mc_allocator_traits<MemPolicy>::syncToDevice(memPolicy, X, size, offset);
  }

  template<typename Allocator = MemPolicy, typename = IsHybridSpace<Allocator>>
  void syncFromDevice(size_type size = 0, std::ptrdiff_t offset = 0)
  {
    if (size == 0)
      mc_allocator_traits<MemPolicy>::syncFromDevice(memPolicy, X, numUsed);
    else
      mc_allocator_traits<MemPolicy>::syncFromDevice(memPolicy, X, size, offset);
  }

private:
  size_type numUsed = 0;
  size_type numReserved = 0;
  T* X = nullptr;
  MemPolicy memPolicy;

  inline static void init_fill_elems(Elem_t* ptr, size_type num_elems, const Elem_t& val)
  {
    if constexpr (std::is_trivial<T>::value)
      mc_allocator_traits<MemPolicy>::fill_n(ptr, num_elems, val);
    else if constexpr (mc_allocator_traits<MemPolicy>::host_visible)
      for (size_type i = 0; i < num_elems; i++)
        new (ptr + i) Elem_t(val);
  }

  inline static void init_copy_elems(const Elem_t* from, size_type num_elems, Elem_t* to)
  {
    if constexpr (mc_allocator_traits<MemPolicy>::host_visible)
    {
      if constexpr (std::is_trivial<T>::value)
        std::copy_n(from, num_elems, to);
      else
        for (size_type i = 0; i < num_elems; i++)
          new (to + i) Elem_t(*(from + i));
    }
  }

  inline void reallocate(size_type n)
  {
    if (numReserved)
      memPolicy.deallocate(X, numReserved);
    X          = memPolicy.allocate(n);
    numUsed     = n;
    numReserved = n;
  }

  inline void static dispose_elems(Elem_t* ptr, size_type num_elems)
  {
    if constexpr (!std::is_trivial<T>::value && mc_allocator_traits<MemPolicy>::host_visible)
      for (size_type i = 0; i < num_elems; i++)
        (ptr + i)->~Elem_t();
  }
};

}

#include "CoreContainers/CoreVectorOperators.h"

namespace simlib
{
template<class T, class C>
struct TermFactory<Vector<T, C>>
{
  using Term_t = BorrowedLeaf<Vector<T, C>>;
  inline static Term_t to_leaf(const Vector<T, C>& a) { return Term_t(a); }
};

class SizeTerm
{
public:
  SizeTerm(int s) : first_extent(s) {}
  SizeTerm(const SizeTerm& src_copy) : first_extent(src_copy.first_extent) {}
  bool operator()(int s) const { return first_extent == s; }

private:
  int first_extent;
};

template<class T>
struct TermFunctor<ConstantLeaf<T>, SizeTerm>
{
  using Elem_t = bool;
  inline static bool apply(const ConstantLeaf<T>&, const SizeTerm&)
  {
    return true;
  }
};

template<class T, class C>
struct TermFunctor<Vector<T, C>, SizeTerm>
{
  using Elem_t = bool;
  inline static bool apply(const Vector<T, C>& v, const SizeTerm& s) { return s(v.size()); }
};


template<class T, class C>
struct TermFunctor<Vector<T, C>, IndexLeaf1>
{
  using Elem_t = T;
  inline static Elem_t apply(const Vector<T, C>& vec, const IndexLeaf1& f) { return vec[f.valBuf()]; }
};

template<class T, class C, class Op, class RHS>
inline void tally_walker_energies(Vector<T, C>& lhs, const Op& op, const ExprHandle<RHS>& rhs)
{
  if (visitTree(rhs, SizeTerm(lhs.size()), AndMerge()))
  {
    for (size_t i = 0; i < lhs.size(); ++i)
    {
      op(lhs[i], visitTree(rhs, IndexLeaf1(i), ActMerge()));
    }
  }
  else
  {
    throw std::runtime_error("Error in tally_walker_energies: LHS and RHS don't conform in CoreVector.");
  }
}

template<class T, class MemPolicy>
bool operator==(const Vector<T, MemPolicy>& lhs, const Vector<T, MemPolicy>& rhs)
{
  static_assert(mc_allocator_traits<MemPolicy>::host_visible, "operator== requires host accessible Vector.");
  if (lhs.size() == rhs.size())
  {
    for (size_t i = 0; i < rhs.size(); i++)
      if (lhs[i] != rhs[i])
        return false;
    return true;
  }
  else
    return false;
}

template<class T, class MemPolicy>
bool operator!=(const Vector<T, MemPolicy>& lhs, const Vector<T, MemPolicy>& rhs)
{
  static_assert(mc_allocator_traits<MemPolicy>::host_visible, "operator== requires host accessible Vector.");
  return !(lhs == rhs);
}

template<class T, class MemPolicy>
std::ostream& operator<<(std::ostream& out, const Vector<T, MemPolicy>& rhs)
{
  static_assert(mc_allocator_traits<MemPolicy>::host_visible, "operator<< requires host accessible Vector.");
  for (size_t i = 0; i < rhs.size(); i++)
    out << rhs[i] << std::endl;
  return out;
}

template<class T, class MemPolicy>
std::istream& operator>>(std::istream& is, Vector<T, MemPolicy>& rhs)
{
  static_assert(mc_allocator_traits<MemPolicy>::host_visible, "operator>> requires host accessible Vector.");
  for (size_t i = 0; i < rhs.size(); i++)
    is >> rhs[i];
  return is;
}

}

#endif
