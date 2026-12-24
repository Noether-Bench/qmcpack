
#ifndef SIMLIB_CONST_ADJUST_H
#define SIMLIB_CONST_ADJUST_H

#include <type_traits>

template<typename CT>
struct PointeeNonConst {
  using type = typename std::add_pointer<typename std::remove_const<typename std::remove_pointer<CT>::type>::type>::type;
};

#endif
