
#ifndef SIMLIB_VARIANT_SUPPORT_HPP
#define SIMLIB_VARIANT_SUPPORT_HPP


namespace simlib
{

template<class T, class R>
constexpr bool has(const R& variant_value)
{
  return std::holds_alternative<T>(variant_value);
}

}

#endif
