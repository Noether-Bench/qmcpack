
#ifndef SIMLIB_TEMPLATE_TYPES_HPP
#define SIMLIB_TEMPLATE_TYPES_HPP

#include <vector>
#include <functional>
#include <memory>
#include <cassert>
#include "RefListWithHead.h"

namespace simlib
{
template<typename T>
using RefList = std::vector<std::reference_wrapper<T>>;

template<typename T>
using OwnedPtr = std::unique_ptr<T>;

template<typename T>
using OwnedPtrList = std::vector<std::unique_ptr<T>>;

template<class TR, class T>
static RefList<TR> makeRefList(std::vector<T>& source_list)
{
  RefList<TR> reference_collection;
  reference_collection.reserve(source_list.size());
  for (int i = 0; i < source_list.size(); ++i)
    reference_collection.push_back(source_list[i]);
  return reference_collection;
}

template<class T>
static RefList<T> ownedAsRefList(const OwnedPtrList<T>& pointer_list)
{
  RefList<T> reference_collection;
  reference_collection.reserve(pointer_list.size());
  for (const OwnedPtr<T>& ptr : pointer_list)
    reference_collection.push_back(*ptr);
  return reference_collection;
}

template<class T2, class T>
static RefList<T2> ownedAsRefList(const OwnedPtrList<T>& pointer_list)
{
  static_assert(!std::is_same_v<T2, T> && std::is_base_of_v<T2, T>);
  RefList<T2> reference_collection;
  reference_collection.reserve(pointer_list.size());
  for (const OwnedPtr<T>& ptr : pointer_list)
    reference_collection.push_back(*ptr);
  return reference_collection;
}

template<class T>
static RefList<T> ptrsAsRefList(const std::vector<T*>& pointer_list)
{
  RefList<T> reference_collection;
  reference_collection.reserve(pointer_list.size());
  for (auto ptr : pointer_list)
    reference_collection.push_back(*ptr);
  return reference_collection;
}

template<class T>
static std::vector<T*> refs_as_ptr_list(const std::vector<std::reference_wrapper<T>>& reference_collection)
{
  std::vector<T*> pointer_list;
  pointer_list.reserve(reference_collection.size());
  for (auto& ref : reference_collection)
    pointer_list.push_back(&ref.get());
  return pointer_list;
}

template<class T>
static std::vector<T*> ownedAsPtrList(const OwnedPtrList<T>& owned_ptr_list)
{
  std::vector<T*> pointer_list;
  pointer_list.reserve(owned_ptr_list.size());
  for (auto& owned_ptr : owned_ptr_list)
    pointer_list.push_back(owned_ptr.get());
  return pointer_list;
}

template<class T>
static RefList<T> ownedAsRefListSubset(const OwnedPtrList<T>& pointer_list, int offset, int len)
{
  assert(offset >= 0);
  assert(offset + len <= pointer_list.size());

  RefList<T> reference_collection;
  reference_collection.reserve(len);
  for (int i = offset; i < offset + len; i++)
    reference_collection.push_back(*pointer_list[i]);

  return reference_collection;
}

template<class T>
static RefList<T> ptrsAsRefListSubset(const std::vector<T*>& pointer_list, int offset, int len)
{
  assert(offset >= 0);
  assert(offset + len <= pointer_list.size());

  RefList<T> reference_collection;
  reference_collection.reserve(len);
  for (int i = offset; i < offset + len; i++)
    reference_collection.push_back(*pointer_list[i]);

  return reference_collection;
}

template<class T>
static RefList<T> refListSubset(const RefList<T>& reference_collection, int offset, int len)
{
  assert(offset >= 0);
  assert(offset + len <= reference_collection.size());

  RefList<T> ref_slice;
  ref_slice.reserve(len);
  for (int i = offset; i < offset + len; i++)
    ref_slice.push_back(reference_collection[i]);

  return ref_slice;
}

}
#endif
