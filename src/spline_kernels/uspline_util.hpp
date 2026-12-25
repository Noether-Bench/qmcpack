

#ifndef SIMLIB_USPLINE_UTILITIES_H
#define SIMLIB_USPLINE_UTILITIES_H

#include "Transport/CollectiveOps.h"
#include "Transport/msg_datatype.h"
#include "CpuBackend/OutputRouter.h"
#include "spline_storage_traits.hpp"
#include <limits>

namespace simlib
{
template<typename T>
inline void broadcast_in_pieces(MpiContext& comm, T* buffer, size_t component_total)
{
  if (comm.size() == 1)
    return;

  size_t chunk_len = (1 << 30) / sizeof(T);
  int n             = static_cast<int>(component_total / chunk_len);

  size_t offset = 0;
  for (int i = 0; i < n; ++i, offset += chunk_len)
  {
    comm.broadcastFromRoot(buffer + offset, static_cast<int>(chunk_len));
  }

  if (offset < component_total)
  {
    comm.broadcastFromRoot(buffer + offset, static_cast<int>(component_total - offset));
  }
}

template<typename SPLBUF>
inline void broadcast_in_pieces(MpiContext& comm, SPLBUF* buffer)
{ broadcast_in_pieces(comm, buffer->param_vec, buffer->coef_count); }

template<typename T, unsigned D>
inline void collectVarToRoot(MpiContext& comm,
                    typename spline_storage_traits<T, D>::SplineTable* buffer,
                    const int num_cols,
                    const std::vector<int>& offset)
{
  std::vector<int> per_rank_sizes(offset.size() - 1, 0);
  for (size_t ib = 0; ib < per_rank_sizes.size(); ib++)
    per_rank_sizes[ib] = offset[ib + 1] - offset[ib];
  const auto& rank_counts_view(per_rank_sizes);
  const size_t element_size_bytes = sizeof(T);
  if (buffer->coef_count * element_size_bytes > std::numeric_limits<int>::max())
  {
    const size_t xs = buffer->x_pitch;
    if (xs * element_size_bytes >= std::numeric_limits<int>::max())
      run_warning() << "Large single message even after splitting by the number of grid points in x direction! "
                    << "Some MPI libraries may not work!" << std::endl;
    const size_t nx = buffer->coef_count / xs;
    const int num_rows  = buffer->coef_count / (num_cols * nx);
    auto gather_column_type = mpi::build_column_datatype(buffer->param_vec, num_rows, num_cols);
    for (size_t iz = 0; iz < nx; iz++)
      comm.collectVarInPlace(buffer->param_vec + xs * iz, gather_column_type, rank_counts_view, offset);
    mpi::release_column_datatype(gather_column_type);
  }
  else
  {
    const int num_rows  = buffer->coef_count / num_cols;
    auto gather_column_type = mpi::build_column_datatype(buffer->param_vec, num_rows, num_cols);
    comm.collectVarInPlace(buffer->param_vec, gather_column_type, rank_counts_view, offset);
    mpi::release_column_datatype(gather_column_type);
  }
}

}
#endif
