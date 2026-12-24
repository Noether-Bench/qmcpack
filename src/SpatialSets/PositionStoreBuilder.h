

#ifndef SIMLIB_POSITION_STORE_BUILDER_H
#define SIMLIB_POSITION_STORE_BUILDER_H

#include "SpatialSets/PositionStore.h"

namespace simlib
{
std::unique_ptr<PositionStore> createPositionStore(
    const PositionStoreKind kind = PositionStoreKind::POSITION_HOST);
}
#endif
