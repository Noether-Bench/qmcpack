

#include "PositionStoreBuilder.h"
#include "SpatialSets/DirectSpacePositions.h"
#include "SpatialSets/OffloadCoordStore.h"

namespace simlib
{
std::unique_ptr<PositionStore> createPositionStore(const PositionStoreKind kind)
{
  if (kind == PositionStoreKind::POSITION_HOST)
    return std::make_unique<DirectSpacePositions>();
  else if (kind == PositionStoreKind::POSITION_OFFLOAD)
    return std::make_unique<OffloadCoordStore>();
  return std::unique_ptr<DirectSpacePositions>();
}
}
