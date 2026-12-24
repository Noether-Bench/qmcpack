

#ifndef SIMLIB_DIRECTSPACE_POSITIONS_H
#define SIMLIB_DIRECTSPACE_POSITIONS_H

#include "SpatialSets/PositionStore.h"
#include "CoreSoA/SoaStorage.h"

namespace simlib
{
class DirectSpacePositions : public PositionStore
{
public:
  using ParticleCoordList = ParticleOnLatticeTraits::ParticleCoordList;
  using WorkFloatType    = MCTraits::WorkFloatType;
  using PointVec     = MCTraits::PointVec;

  DirectSpacePositions() : PositionStore(PositionStoreKind::POSITION_HOST) {}

  std::unique_ptr<PositionStore> makeReplica() override { return std::make_unique<DirectSpacePositions>(*this); }

  const PositionSoaBuffer& getAllPositions() const override { return PosSoa; }

  PointVec getOnePosition(size_t iat) const override { return PosSoa[iat]; }

  void resize(size_t n) override { PosSoa.resize(n); }

  void setAllPositions(const ParticleCoordList& R) override
  {
    resize(R.size());
    PosSoa.fillFromAos(R);
  }

  void setParticlePosAt(const PointVec& pos, size_t iat) override { PosSoa(iat) = pos; }

  void batch_acceptPositions(const RefListWithHead<PositionStore>& pos_store_list,
                            size_t iat,
                            const std::vector<PointVec>& candidate_positions,
                            const std::vector<bool>& accepted_flags) const override
  {
    assert(this == &pos_store_list.getHead());
    for (size_t iw = 0; iw < accepted_flags.size(); iw++)
      if (accepted_flags[iw])
        pos_store_list[iw].setParticlePosAt(candidate_positions[iw], iat);
  }

  size_t size() const override { return PosSoa.size(); }

private:
  PositionSoaBuffer PosSoa;
};
}
#endif
