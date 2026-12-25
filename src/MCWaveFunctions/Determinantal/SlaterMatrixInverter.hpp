
#ifndef SIMLIB_SLATER_MATRIX_INVERTER_H
#define SIMLIB_SLATER_MATRIX_INVERTER_H

#include "type_traits/template_kinds.hpp"
#include "type_traits/complex_support.hpp"
#include "CoreContainers/CoreVector.h"
#include "CoreContainers/CoreMatrix.h"
#include "QueueTypes.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{

template<typename INV_VALUE, typename SCALAR>
class SlaterMatrixInverter
{
  using InverterRealType = RealOf<INV_VALUE>;
  using LogPsiValue         = std::complex<InverterRealType>;

  template<typename T>
  using PinnedStagedMatrix = Table2D<T, PageLockedMappedAllocator<T>>;
  template<typename T>
  using PinnedVector = Vector<T, PageLockedMappedAllocator<T>>;

public:
  virtual ~SlaterMatrixInverter() = default;

  virtual void batch_inverse_transposed(accel_ops::WorkQueueBase& queue,
                                   const RefList<const PinnedStagedMatrix<SCALAR>>& src_mats,
                                   const RefList<PinnedStagedMatrix<SCALAR>>& inverse_mats,
                                   PinnedVector<LogPsiValue>& log_det_vec) = 0;
};

}

#endif
