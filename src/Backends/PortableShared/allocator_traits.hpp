

#ifndef SIMLIB_MEMORY_ACCESS_H
#define SIMLIB_MEMORY_ACCESS_H

#include <algorithm>

namespace simlib
{
template<class Allocator>
struct mc_allocator_traits
{
  using value_type = typename Allocator::value_type;

  static constexpr bool host_visible = true;
  static constexpr bool has_dual_copy      = false;

  static void fill_n(value_type* ptr, size_t n, const value_type& value) { std::fill_n(ptr, n, value); };

  static void attachExternal(Allocator& from, Allocator& to, std::ptrdiff_t element_offset);
  static void syncToDevice(Allocator& a, value_type* host_base, size_t n, size_t offset = 0);
  static void syncFromDevice(Allocator& a, value_type* host_base, size_t n, size_t offset = 0);
  static void intraDeviceCopyN(Allocator& a, size_t to, size_t n, size_t from);
};

template<class Allocator>
using IsHostAccessible = std::enable_if_t<mc_allocator_traits<Allocator>::host_visible>;

template<class Allocator>
using IsNotHostAccessible = std::enable_if_t<!mc_allocator_traits<Allocator>::host_visible>;

template<class Allocator>
using IsHybridSpace = std::enable_if_t<mc_allocator_traits<Allocator>::has_dual_copy>;
}

#endif
