
#ifndef SIMLIB_SPLINEPOSITION_HPP
#define SIMLIB_SPLINEPOSITION_HPP

namespace simlib
{

template<typename T, typename TFRACTION>
inline void splitSplinePosition(int& ind, TFRACTION& dx, const T x, const int upper_index)
{
  if (x < 0)
  {
    ind = 0;
    dx  = T(0);
  }
  else
  {
    T integer_part;
    dx = std::modf(x, &integer_part);
    ind = static_cast<int>(integer_part);
    if (ind > upper_index)
    {
      ind = upper_index;
      dx  = T(1) - std::numeric_limits<T>::epsilon();
    }
  }
}
}
#endif
