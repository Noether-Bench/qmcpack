
#ifndef SIMLIB_STRING_UTILS_HPP
#define SIMLIB_STRING_UTILS_HPP

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sstream>
#include <type_traits>
#include <vector>

namespace simlib
{

template<typename Integer>
inline std::string leftPadDigits(Integer value, std::size_t width)
{
  static_assert(std::is_integral_v<Integer>, "leftPadDigits expects an integer value");
  std::string text = std::to_string(value);
  if (text.size() < width)
    text.insert(value < 0 ? 1 : 0, width - text.size(), '0');
  return text;
}

std::string lowercaseCopy(const std::string_view s);

std::string renderFormatted(const char* format, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;

namespace string_helpers
{
std::vector<std::string_view> splitIntoGroups(const std::string_view s, const std::string_view separators);
std::string_view trimWhitespace(const std::string_view s);
}

template<typename T>
inline T parseFloating(const std::string_view raw_stream)
{
  static_assert(std::is_floating_point_v<T>);
  T result;
#if _GLIBCXX_RELEASE > 10
  auto [prt, ec] = std::from_chars(raw_stream.data(), raw_stream.data() + raw_stream.size(), result, std::chars_format::general);
  if (ec != std::errc())
    throw std::runtime_error("Could not convert from string to real value");
#else
  std::string cstring_copy(raw_stream);
  result = static_cast<T>(atof(cstring_copy.c_str()));
#endif
  return result;
}

template<typename T>
inline T parseInteger(const std::string_view raw_stream)
{
  static_assert(std::is_integral_v<T>);
  T result{};
#if _GLIBCXX_RELEASE > 10
  auto [prt, ec] = std::from_chars(raw_stream.data(), raw_stream.data() + raw_stream.size(), result);
  if (ec != std::errc())
  {
    if (ec == std::errc::result_out_of_range)
      throw std::range_error("Value out of range for integral type parameter of parseInteger");
    else
    {
      std::ostringstream msg;
      msg << "Could not convert from string " << std::string(raw_stream) << " to int!";
      throw std::runtime_error(msg.str());
    }
  }
#else
  std::string cstring_copy(raw_stream);
  if constexpr (std::is_same_v<T, int>)
    result = atoi(cstring_copy.c_str());
  else if constexpr (std::is_same_v<T, long>)
    result = atol(cstring_copy.c_str());
  else if constexpr (std::is_same_v<T, long long>)
    result = atol(cstring_copy.c_str());
  else
    throw std::runtime_error("unsupported type for string to integral type conversion with pre v.10 stdlibc++!");
#endif
  return result;
}

}

#endif
