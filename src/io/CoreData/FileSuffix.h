

#ifndef CORE_FILE_SUFFIX_H
#define CORE_FILE_SUFFIX_H

#include <string_view>

inline std::string_view pathSuffix(const std::string_view str)
{
  size_t pos = str.find_last_of('.');
  if (pos == std::string_view::npos)
    return std::string_view();
  return str.substr(pos + 1);
}
#endif
