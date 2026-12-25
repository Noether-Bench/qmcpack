

#ifndef SIMLIB_TMOVE_RECORD_H
#define SIMLIB_TMOVE_RECORD_H

#include "ConfigDefs.h"

namespace simlib
{
struct TmoveRecord : public MCTraits
{
  IndexInteger PID;
  WorkFloatType BranchWeight;
  PointVec NodeSpacing;
  inline TmoveRecord() : PID(-1), BranchWeight(1.0) {}
  inline TmoveRecord(IndexInteger id, WorkFloatType w, const PointVec& d) : PID(id), BranchWeight(w), NodeSpacing(d) {}
};
}
#endif
