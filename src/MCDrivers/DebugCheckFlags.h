

#ifndef SIMLIB_DEBUGCHECKFLAGS_H
#define SIMLIB_DEBUGCHECKFLAGS_H

#include <cstdint>

namespace simlib
{
enum class DebugCheckFlags : uint_fast8_t
{
  NO_MODES             = 0x0,
  VERIFY_LOGGRAD_AFTER_LOAD  = 0x1,
  VERIFY_LOGGRAD_AFTER_MOVES = 0x2,
  VERIFY_LOGGRAD_AFTER_TMOVE = 0x3,
};

constexpr bool operator&(DebugCheckFlags x, DebugCheckFlags y)
{
  return (static_cast<uint_fast8_t>(x) & static_cast<uint_fast8_t>(y)) != 0x0;
}

constexpr DebugCheckFlags operator|(DebugCheckFlags x, DebugCheckFlags y)
{
  return static_cast<DebugCheckFlags>(static_cast<uint_fast8_t>(x) | static_cast<uint_fast8_t>(y));
}

constexpr DebugCheckFlags operator~(DebugCheckFlags x) { return static_cast<DebugCheckFlags>(~static_cast<uint_fast8_t>(x)); }

inline DebugCheckFlags& operator|=(DebugCheckFlags& x, DebugCheckFlags y)
{
  x = x | y;
  return x;
}
}
#endif
