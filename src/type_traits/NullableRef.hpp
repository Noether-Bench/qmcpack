
#ifndef SIMLIB_NULLABLEREF_HPP
#define SIMLIB_NULLABLEREF_HPP

#include <functional>
#include <optional>

namespace simlib
{
template<typename T>
using NullableRef = std::optional<std::reference_wrapper<T>>;

template<typename T>
constexpr auto makeNullableRef(T& obj)
{
  return std::make_optional<std::reference_wrapper<T>>(obj);
}
}
#endif
