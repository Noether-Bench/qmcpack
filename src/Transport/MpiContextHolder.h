


#ifndef SIMLIB_MPI_CONTEXT_HOLDER_H
#define SIMLIB_MPI_CONTEXT_HOLDER_H

#include "Transport/MpiContext.h"

namespace simlib
{
class MpiContextHolder
{
public:
  using native_handle_type = MpiContext::native_handle_type;

  MpiContextHolder(MpiContext& c);

  inline int getGroupIndex() const { return mpiContext.getGroupIndex(); }

  inline MpiContext& getMpiContext() const { return mpiContext; }

  inline native_handle_type getNativeHandle() const { return mpiContext.getNativeHandle(); }

  inline bool is_root_rank() const { return !mpiContext.rank(); }

  inline int rank() const { return mpiContext.rank(); }

protected:
  MpiContext& mpiContext;
};

}
#endif
