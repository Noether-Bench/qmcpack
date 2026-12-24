#ifndef SIMLIB_UNIFORMABORTERROR_H
#define SIMLIB_UNIFORMABORTERROR_H
#include <stdexcept>

namespace simlib
{
class UniformAbortError : public std::runtime_error
{
public:
  UniformAbortError(const std::string& error_text) : std::runtime_error(error_text) {}
  UniformAbortError(const char* error_text) : std::runtime_error(error_text) {}
};

}

#endif
