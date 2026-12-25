

#ifndef SIMLIB_POSITIONSTORE_H
#define SIMLIB_POSITIONSTORE_H

#include <memory>
#include "ConfigDefs.h"
#include "CoreSoA/SoaStorage.h"
#include "type_traits/template_kinds.hpp"

namespace simlib
{
class WorkspacePool;

enum class PositionStoreKind
{
  POSITION_HOST,
  POSITION_OFFLOAD,
};

class PositionStore
{
public:
  using WorkFloatType     = MCTraits::WorkFloatType;
  using PointVec      = MCTraits::PointVec;
  using ParticleCoordList  = ParticleOnLatticeTraits::ParticleCoordList;
  using PositionSoaBuffer = SoaStorage<WorkFloatType, MCTraits::DIM>;

  PositionStore(const PositionStoreKind requested_kind) : store_kind_(requested_kind) {}

  PositionStore(const PositionStore&)            = default;
  PositionStore& operator=(const PositionStore&) = delete;

  PositionStoreKind getStoreKind() const { return store_kind_; }

  virtual ~PositionStore() = default;

  virtual std::unique_ptr<PositionStore> makeReplica() = 0;

  virtual void resize(size_t n) = 0;
  virtual size_t size() const = 0;

  virtual void setAllPositions(const ParticleCoordList& R) = 0;
  virtual void setParticlePosAt(const PointVec& pos, size_t iat) = 0;
  virtual void batch_stageProposedPos(const RefListWithHead<PositionStore>& pos_store_list,
                                size_t iat,
                                const std::vector<PointVec>& candidate_positions) const
  {
    assert(this == &pos_store_list.getHead());
  }

  virtual void batch_acceptPositions(const RefListWithHead<PositionStore>& pos_store_list,
                                    size_t iat,
                                    const std::vector<PointVec>& candidate_positions,
                                    const std::vector<bool>& accepted_flags) const = 0;

  virtual const PositionSoaBuffer& getAllPositions() const = 0;
  virtual PointVec getOnePosition(size_t iat) const = 0;

  virtual void registerResources(WorkspacePool& resource_bundle) const {}

  virtual void borrowResource(WorkspacePool& resource_bundle,
                               const RefListWithHead<PositionStore>& pos_store_list) const
  {}

  virtual void returnResource(WorkspacePool& resource_bundle,
                               const RefListWithHead<PositionStore>& pos_store_list) const
  {}

  virtual void endSingleMoves() {}

protected:
  const PositionStoreKind store_kind_;
};
}
#endif
