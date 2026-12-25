

#ifndef SIMLIB_DIST_TABLE_MODE_H
#define SIMLIB_DIST_TABLE_MODE_H

#include <cstdint>

namespace simlib
{
enum class DistTableMode : uint_fast8_t
{
  NO_MODES = 0x0,
  FULL_TABLE_ALWAYS = 0x1,
  VP_FULL_TABLE_HOST = 0x2,
  HOST_TEMP_DATA = 0x4,
};

constexpr bool operator&(DistTableMode x, DistTableMode y)
{
  return (static_cast<uint_fast8_t>(x) & static_cast<uint_fast8_t>(y)) != 0x0;
}

constexpr DistTableMode operator|(DistTableMode x, DistTableMode y)
{
  return static_cast<DistTableMode>(static_cast<uint_fast8_t>(x) | static_cast<uint_fast8_t>(y));
}

constexpr DistTableMode operator~(DistTableMode x) { return static_cast<DistTableMode>(~static_cast<uint_fast8_t>(x)); }

inline DistTableMode& operator|=(DistTableMode& x, DistTableMode y)
{
  x = x | y;
  return x;
}
}
#endif
