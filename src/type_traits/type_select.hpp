
#ifndef SIMLIB_TYPE_SELECT_H
#define SIMLIB_TYPE_SELECT_H

#include <type_traits>

namespace simlib
{

template<typename V1, typename V2, typename T>
struct IfSameType : std::bool_constant<std::is_same<V1, V2>::value>
{
  using type = T;
};

template<typename T>
struct fallback_type : std::true_type
{
  using type = T;
};
}

#endif
