
#ifndef SIMLIB_CONTAINER_FORMAT_HPP
#define SIMLIB_CONTAINER_FORMAT_HPP

#include <iostream>
#include <vector>
#include <map>
#include <string>

namespace simlib
{

template<typename T>
std::ostream& operator<<(std::ostream& out, const std::vector<T>& rhs)
{
  out << "[";
  auto borrow_pos = rhs.begin();
  while (borrow_pos != rhs.end())
  {
    const T run_value = *borrow_pos;
    size_t count      = 1;
    while (++borrow_pos != rhs.end() && *borrow_pos == run_value)
      count++;
    out << run_value;
    if (count > 1)
      out << "(x" << count << ")";
    if (borrow_pos != rhs.end())
      out << ", ";
  }
  out << "]";
  return out;
}

template<typename T>
std::ostream& operator<<(std::ostream& out, const std::map<std::string, T>& rhs)
{
  auto borrow_pos = rhs.begin();
  while (borrow_pos != rhs.end())
  {
    out << "\"" <<  borrow_pos->first << "\"";
    if (++borrow_pos != rhs.end())
      out << " ";
  }
  return out;
}

}
#endif
