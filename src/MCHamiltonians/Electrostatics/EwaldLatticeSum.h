

#ifndef SIMLIB_EWALD_REF_H
#define SIMLIB_EWALD_REF_H

#include <vector>
#include "CoreContainers/FixedVector.h"
#include "CoreContainers/FullTensor.h"

namespace simlib
{
namespace ewaldlatticesum
{
enum
{
  DIM = 3
};

using index_t = int;
using scalar_t = double;
using LatticeIndex = FixedVector<index_t, DIM>;
using SpatialVector = FixedVector<scalar_t, DIM>;
using DimTensor = FullTensor<scalar_t, DIM>;
using PositionList = std::vector<SpatialVector>;
using PointChargeList = std::vector<scalar_t>;

scalar_t periodicEnergy(const DimTensor& a, const PositionList& R, const PointChargeList& Q, scalar_t tol = 1e-10);

}
}

#endif
