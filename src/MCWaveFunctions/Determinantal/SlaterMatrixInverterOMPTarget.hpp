
#ifndef SIMLIB_DIRAC_MATRIX_COMPUTE_OMPTARGET_H
#define SIMLIB_DIRAC_MATRIX_COMPUTE_OMPTARGET_H

#include <algorithm>

#include "ConfigDefs.h"
#include "CPU/BlasThreadScope.h"
#include "CoreContainers/CoreMatrix.h"
#include "OmpDevice/DeviceBLAS_Offload.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "SlaterMatrix.h"
#include "type_traits/complex_support.hpp"
#include "type_traits/template_kinds.hpp"
#include "Threading/OmpSupport.h"
#include "CPU/VECTORIZED/algorithm.hpp"
#include "SlaterMatrixInverter.hpp"

namespace simlib
{
template<typename VALUE_PREC, typename SCALAR = VALUE_PREC>
class SlaterMatrixInverterOMPTarget : public SlaterMatrixInverter<VALUE_PREC, SCALAR>
{
public:
  using HighPrecNumber = RealOf<VALUE_PREC>;
  using LogPsiValue     = std::complex<HighPrecNumber>;

  template<typename T>
  using PinnedStagedMatrix = Table2D<T, PageLockedMappedAllocator<T>>;
  template<typename T>
  using PinnedVector = Vector<T, PageLockedMappedAllocator<T>>;

private:
  SlaterMatrix<VALUE_PREC> dirac_engine_;

public:
  SlaterMatrixInverterOMPTarget() = default;

  template<typename MAT_VALUE>
  inline void inverse_transposed(const PinnedStagedMatrix<MAT_VALUE>& src_mat,
                               PinnedStagedMatrix<MAT_VALUE>& inverted_matrix,
                               LogPsiValue& log_determinant)
  {
    dirac_engine_.inverse_transposed(src_mat, inverted_matrix, log_determinant);
    log_determinant = -log_determinant;
    inverted_matrix.syncToDevice();
  }

  template<typename MAT_VALUE>
  inline void batch_inverseTransposed(const RefList<const PinnedStagedMatrix<MAT_VALUE>>& src_mats,
                                 const RefList<PinnedStagedMatrix<MAT_VALUE>>& inverse_mats,
                                 PinnedVector<LogPsiValue>& log_det_vec)
  {
    const int nw = src_mats.size();
    for (int iw = 0; iw < nw; iw++)
    {
      dirac_engine_.inverse_transposed(src_mats[iw].get(), inverse_mats[iw].get(), log_det_vec[iw]);
      log_det_vec[iw] = -log_det_vec[iw];
    }
    std::for_each(inverse_mats.begin(), inverse_mats.end(), [](auto& inv_mat) { inv_mat.get().syncToDevice(); });
  }

  void batch_inverse_transposed(accel_ops::WorkQueueBase& unused_queue,
                           const RefList<const PinnedStagedMatrix<SCALAR>>& src_mats,
                           const RefList<PinnedStagedMatrix<SCALAR>>& inverse_mats,
                           PinnedVector<LogPsiValue>& log_det_vec) override
  { batch_inverseTransposed(src_mats, inverse_mats, log_det_vec); }
};

extern template class SlaterMatrixInverterOMPTarget<double, float>;
extern template class SlaterMatrixInverterOMPTarget<double, double>;
extern template class SlaterMatrixInverterOMPTarget<std::complex<double>, std::complex<float>>;
extern template class SlaterMatrixInverterOMPTarget<std::complex<double>, std::complex<double>>;
}

#endif
