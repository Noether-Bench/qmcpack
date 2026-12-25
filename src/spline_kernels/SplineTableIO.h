

#ifndef SIMLIB_SPLINE_TABLE_IO_H
#define SIMLIB_SPLINE_TABLE_IO_H

#include "hdf/h5io_store.h"
#include "Transport/MpiContext.h"

namespace simlib
{
template<typename T>
class SplineBlockBase;
template<typename T>
class SplineBlock1D;

template<typename ST>
class SplineTableIO
{
public:
  static bool read(SplineBlockBase<ST>& spline, h5io_store& h5f);
  static bool write(SplineBlockBase<ST>& spline, h5io_store& h5f);

  static bool read(SplineBlock1D<ST>& spline, h5io_store& h5f);
  static bool write(SplineBlock1D<ST>& spline, h5io_store& h5f);

  static void collectVarToRoot(SplineBlockBase<ST>& spline, size_t block_rank, const std::vector<int>& offset, MpiContext& comm);
  static void broadcastFromRoot(SplineBlockBase<ST>& spline, size_t block_rank, MpiContext& comm);

  static void collectVarToRoot(SplineBlock1D<ST>& spline, size_t stride, const std::vector<int>& offset, MpiContext& comm);
  static void broadcastFromRoot(SplineBlock1D<ST>& spline, MpiContext& comm);
};

extern template class SplineTableIO<float>;
extern template class SplineTableIO<double>;


}
#endif
