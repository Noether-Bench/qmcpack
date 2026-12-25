
#include "SplineTableIO.h"
#include <sstream>
#include "spline_kernels/SplineBlockBase.hpp"
#include "spline_kernels/SplineBlock1D.hpp"
#include "spline_kernels/uspline_engine.hpp"
#include "spline_kernels/uspline_util.hpp"

namespace simlib
{
template<typename ST>
bool SplineTableIO<ST>::read(SplineBlockBase<ST>& spline, h5io_store& h5f)
{
  std::ostringstream o;
  bool result_ok = true;
  int block_counter = 0;
  do
  {
    o << "spline_" << block_counter;
    uspline_engine<ST, 3> spline_block_view(spline.blockAt(block_counter));
    result_ok = h5f.loadValue(spline_block_view, o.str());
    block_counter++;
  } while (block_counter < spline.splineBlockTotal() && result_ok);
  return result_ok;
}

template<typename ST>
bool SplineTableIO<ST>::write(SplineBlockBase<ST>& spline, h5io_store& h5f)
{
  std::ostringstream o;
  bool result_ok = true;
  int block_counter = 0;
  do
  {
    o << "spline_" << block_counter;
    uspline_engine<ST, 3> spline_block_view(spline.blockAt(block_counter));
    result_ok = h5f.storeValue(spline_block_view, o.str());
    block_counter++;
  } while (block_counter < spline.splineBlockTotal() && result_ok);
  return result_ok;
}

template<typename ST>
bool SplineTableIO<ST>::read(SplineBlock1D<ST>& spline, h5io_store& h5f)
{
  uspline_engine<ST, 1> spline_block_view(*spline.getSplineHandle());
  return h5f.loadValue(spline_block_view, "radial_spline");
}

template<typename ST>
bool SplineTableIO<ST>::write(SplineBlock1D<ST>& spline, h5io_store& h5f)
{
  uspline_engine<ST, 1> spline_block_view(*spline.getSplineHandle());
  return h5f.storeValue(spline_block_view, "radial_spline");
}

template<typename ST>
void SplineTableIO<ST>::collectVarToRoot(SplineBlockBase<ST>& spline,
                              size_t block_rank,
                              const std::vector<int>& offset,
                              MpiContext& comm)
{
  if (comm.size() == 1)
    return;
  auto& spline_block = spline.blockAt(block_rank);
  simlib::collectVarToRoot<ST, 3>(comm, &spline_block, spline_block.z_step, offset);
}

template<typename ST>
void SplineTableIO<ST>::broadcastFromRoot(SplineBlockBase<ST>& spline, size_t block_rank, MpiContext& comm)
{
  if (comm.size() == 1)
    return;
  broadcast_in_pieces(comm, &spline.blockAt(block_rank));
}

template<typename ST>
void SplineTableIO<ST>::collectVarToRoot(SplineBlock1D<ST>& spline,
                              size_t stride,
                              const std::vector<int>& offset,
                              MpiContext& comm)
{
  if (comm.size() == 1)
    return;
  simlib::collectVarToRoot<ST, 1>(comm, spline.getSplineHandle(), stride, offset);
}

template<typename ST>
void SplineTableIO<ST>::broadcastFromRoot(SplineBlock1D<ST>& spline, MpiContext& comm)
{
  if (comm.size() == 1)
    return;
  broadcast_in_pieces(comm, spline.getSplineHandle());
}

template class SplineTableIO<float>;
template class SplineTableIO<double>;
}
