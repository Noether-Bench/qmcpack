
#include "StringHelpers.hpp"
#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstdio>

namespace simlib
{
using std::size_t;
using std::string_view;

std::string renderFormatted(const char* format, ...)
{
  std::va_list args;
  va_start(args, format);
  const int length = std::vsnprintf(nullptr, 0, format, args);
  va_end(args);
  if (length < 0)
    throw std::runtime_error("Error formatting string");

  std::string text(static_cast<std::size_t>(length) + 1, '\0');
  va_start(args, format);
  const int written = std::vsnprintf(text.data(), text.size(), format, args);
  va_end(args);
  if (written != length)
    throw std::runtime_error("Error formatting string");
  text.resize(length);
  return text;
}


std::string lowercaseCopy(const std::string_view s)
{
  std::string lowered{s};
  std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return lowered;
}

namespace string_helpers
{
std::vector<std::string_view> splitIntoGroups(const string_view s, const string_view separators)
{
  std::vector<std::string_view> axis_tokens;
  size_t right = 0;
  size_t left  = 0;
  while (true)
  {
    left = s.find_first_not_of(separators, right);
    if (left == s.npos)
      break;
    else
      right = s.find_first_of(separators, left);
    if (right == s.npos)
      right = s.size();
    size_t count = right - left;
    axis_tokens.push_back(s.substr(left, count));
  }
  return axis_tokens;
}

std::string_view trimWhitespace(const string_view s)
{
  std::string_view separators = " \t\n\0";
  size_t left                 = s.find_first_not_of(separators, 0);
  if (left != s.npos) {
    size_t right = s.find_last_not_of(separators, s.npos);
    return s.substr(left, right - left + 1);
  }
  else
    return std::string_view{};
}
}


}
