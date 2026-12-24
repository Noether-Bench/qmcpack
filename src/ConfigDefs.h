

#ifndef SIMLIB_TRAITS_H
#define SIMLIB_TRAITS_H

#include <config.h>
#include <string>
#include <vector>
#include <map>
#include "type_traits/MCTypes.h"
#include "CoreData/CoreElementBase.h"
#include "CoreData/PeriodicFileSpec.h"
#include "SpatialSets/PeriodicCell/BravaisCell.h"
#include "SpatialSets/ParticleCommon/ParticleArray.h"
#include "Backends/CpuBackend/OutputRouter.h"
#include "Transport/MpiContext.h"

#define TRACE_MEMORY(msg)

#define TRACE_PSI_BUFFER(who, msg)

namespace simlib
{
struct MCTraits
{
  enum
  {
    DIM     = CORE_DIM,
    DIM_VDL = CORE_DIM + 2
  };
  using BasePrecisionTypes      = MCTypes<CORE_PRECISION, DIM>;
  using FullTypes      = MCTypes<CORE_PRECISION_FULL, DIM>;
  using WorkFloatType    = BasePrecisionTypes::WorkFloatType;
  using ComplexNum = BasePrecisionTypes::ComplexNum;
  using ValueType   = BasePrecisionTypes::ValueType;
  using PointVec     = BasePrecisionTypes::PointVec;
  using SpatialDeriv    = BasePrecisionTypes::SpatialDeriv;
  using SpatialTensor  = BasePrecisionTypes::SpatialTensor;
  using IndexInteger         = CORE_INDEXTYPE;
  using FullReal  = FullTypes::WorkFloatType;
  using FullValue = FullTypes::ValueType;
  using PropertyRecord = NamedLogSink<FullReal>;

  using ParticleGroupIndexes = std::vector<std::pair<int, int>>;
};

using PeriodicCell = BravaisCell<CORE_PRECISION_FULL, CORE_DIM>;

struct ParticleOnLatticeTraits
{
  using FullTypes = MCTraits::FullTypes;

  using IntIndex   = int;
  using ScalarReal  = FullTypes::WorkFloatType;
  using FullComplex = FullTypes::ComplexNum;

  using ParticlePoint = MCTraits::BasePrecisionTypes::PointVec;
  using BaseTensor          = MCTraits::BasePrecisionTypes::SpatialTensor;

  using ParticleIntList  = ParticleArray<IntIndex>;
  using ParticleRealList = ParticleArray<ScalarReal>;
  using ParticleCoordList    = ParticleArray<ParticlePoint>;
  using ParticleTensorList = ParticleArray<BaseTensor>;

  using ParticleDerivVec    = Vector<FullTypes::SpatialDeriv>;
  using ParticleSecondDeriv   = Vector<FullTypes::ValueType>;
  using ParticleValue = FullTypes::ValueType;
};

}

#endif
