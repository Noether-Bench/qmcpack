

#ifndef SIMLIB_COORDFRAME_H
#define SIMLIB_COORDFRAME_H

namespace simlib
{
enum class CoordFrame
{
  Euclidean = 0,
  PeriodicCell
};
inline std::ostream& operator<<(std::ostream& out_stream, CoordFrame frame_value)
{
  switch (frame_value)
  {
  case CoordFrame::Euclidean:
    out_stream << "Euclidean";
    break;
  case CoordFrame::PeriodicCell:
    out_stream << "PeriodicCell";
    break;
  }
  return out_stream;
}

inline std::istream& operator>>(std::istream& in_stream, CoordFrame& frame_value)
{
  int frame_code;
  in_stream >> frame_code;
  frame_value = static_cast<CoordFrame>(frame_code);
  return in_stream;
}

}
#endif
