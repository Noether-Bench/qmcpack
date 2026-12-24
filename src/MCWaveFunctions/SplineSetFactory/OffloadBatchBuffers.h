

#ifndef SIMLIB_OFFLOAD_BATCH_BUFFERS_H
#define SIMLIB_OFFLOAD_BATCH_BUFFERS_H

#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "WorkspacePool.h"

namespace simlib
{

template<typename ST, typename TT>
struct OffloadBatchBuffers : public ReusableObject
{
  Table2D<TT, PageLockedMappedAllocator<TT>> batch_partial_ratios;
  Table2D<TT, PageLockedMappedAllocator<TT>> ratio_grad_private;
  Vector<ST, PageLockedMappedAllocator<ST>> batch_device_scratch;
  Vector<TT, PageLockedMappedAllocator<TT>> batch_eval_scratch;
  Vector<ST, PageLockedMappedAllocator<ST>> batch_pos_copy;
  Table2D<char, PageLockedMappedAllocator<char>> upload_buffer;
  Vector<char, PageLockedMappedAllocator<char>> det_ratios_staging;

  OffloadBatchBuffers() : ReusableObject("OffloadBatchBuffers") {}

  OffloadBatchBuffers(const OffloadBatchBuffers&) : OffloadBatchBuffers() {}

  std::unique_ptr<ReusableObject> makeReplica() const override
  { return std::make_unique<OffloadBatchBuffers>(*this); }
};
}
#endif
