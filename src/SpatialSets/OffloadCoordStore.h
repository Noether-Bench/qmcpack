

#ifndef SIMLIB_OFFLOAD_COORD_STORE_H
#define SIMLIB_OFFLOAD_COORD_STORE_H

#include "SpatialSets/PositionStore.h"
#include "CoreSoA/SoaStorage.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "ParticleSystem.h"
#include "WorkspacePool.h"

namespace simlib
{
class OffloadCoordStore : public PositionStore
{
public:
  OffloadCoordStore()
      : PositionStore(PositionStoreKind::POSITION_OFFLOAD),
        activePosSync_timer_(allocGlobalTimer("PosOMPTarget::copyActivePos", timer_level_detailed))
  {}

  OffloadCoordStore(const OffloadCoordStore& in)
      : PositionStore(PositionStoreKind::POSITION_OFFLOAD),
        PosSoa(in.PosSoa),
        activePosSync_timer_(in.activePosSync_timer_)
  {
    Coord_hostview.attachExternal(PosSoa.size(), PosSoa.capacity(), PosSoa.data());
    pushPositionsToDevice();
  }

  std::unique_ptr<PositionStore> makeReplica() override
  {
    return std::make_unique<OffloadCoordStore>(*this);
  }

  void resize(size_t n) override
  {
    if (PosSoa.size() != n)
    {
      PosSoa.resize(n);
      Coord_hostview.attachExternal(PosSoa.size(), PosSoa.capacity(), PosSoa.data());
    }
  }

  size_t size() const override { return Coord_hostview.size(); }

  void setAllPositions(const ParticleCoordList& R) override
  {
    resize(R.size());
    Coord_hostview.fillFromAos(R);
    pushPositionsToDevice();
    is_batch_new_pos_ready = false;
  }

  void setParticlePosAt(const PointVec& pos, size_t iat) override
  {
    Coord_hostview(iat)        = pos;
    host_pos_dirty_ = true;
  }

  void batch_stageProposedPos(const RefListWithHead<PositionStore>& pos_store_list,
                        size_t iat,
                        const std::vector<PointVec>& candidate_positions) const override
  {
    assert(this == &pos_store_list.getHead());
    ScopedWallTimer pos_sync_scope(activePosSync_timer_);

    auto& coords_head = pos_store_list.getDowncastHead<OffloadCoordStore>();
    BatchCoordMem& batch_buffers = coords_head.batch_mem_handle_;
    batch_buffers.loadProposals(pos_store_list.size(), candidate_positions);
    updateDeviceCopy(batch_buffers.batch_new_pos);

    coords_head.is_batch_new_pos_ready = true;
  }

  void batch_acceptPositions(const RefListWithHead<PositionStore>& pos_store_list,
                            size_t iat,
                            const std::vector<PointVec>& candidate_positions,
                            const std::vector<bool>& accepted_flags) const override
  {
    assert(this == &pos_store_list.getHead());
    const size_t nw         = pos_store_list.size();
    auto& coords_head     = pos_store_list.getDowncastHead<OffloadCoordStore>();
    BatchCoordMem& batch_buffers  = coords_head.batch_mem_handle_;
    auto& batch_new_pos        = batch_buffers.batch_new_pos;
    auto& batch_accept_indices = batch_buffers.batch_accept_indices;

    if (!is_batch_new_pos_ready)
    {
      batch_stageProposedPos(pos_store_list, iat, candidate_positions);
      run_warning() << "This message only appear in units tests. Report a bug if seen in production code." << std::endl;
    }

    coords_head.is_batch_new_pos_ready = false;

    batch_accept_indices.resize(nw);
    auto* restrict accepted_walker_index = batch_accept_indices.data();

    size_t accepted_updates = 0;
    for (int iw = 0; iw < nw; iw++)
      if (accepted_flags[iw])
        accepted_walker_index[accepted_updates++] = iw;

    for (size_t i = 0; i < accepted_updates; i++)
    {
      const int iw   = accepted_walker_index[i];
      auto& pos_store = pos_store_list.getDowncastElement<OffloadCoordStore>(iw);
      pos_store.Coord_hostview(iat) = -batch_new_pos[iw];
    }

    if (accepted_updates == 0)
      return;

    scatterAcceptedToDevice(batch_buffers, accepted_walker_index, accepted_updates, iat);
  }

  const PositionSoaBuffer& getAllPositions() const override { return Coord_hostview; }
  PointVec getOnePosition(size_t iat) const override { return Coord_hostview[iat]; }

  void endSingleMoves() override
  {
    is_batch_new_pos_ready = false;
    if (host_pos_dirty_)
    {
      pushPositionsToDevice();
      host_pos_dirty_ = false;
    }
  }

  const WorkFloatType* getCoordDevicePtr() const { return PosSoa.offload_pointer(); }

  const auto& getBatchNewPosBuffer() const { return batch_mem_handle_.fetchResource().batch_new_pos; }

  void registerResources(WorkspacePool& resource_bundle) const override
  {
    auto resource_slot = resource_bundle.registerWorkspace(std::make_unique<BatchCoordMem>());
  }

  void borrowResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PositionStore>& pos_store_list) const override
  {
    BatchCoordMem& batch_buffers = pos_store_list.getDowncastHead<OffloadCoordStore>().batch_mem_handle_ =
        resource_bundle.borrowWorkspace<BatchCoordMem>();

    auto& batch_coord_dev_ptrs(batch_buffers.batch_coord_dev_ptrs);
    const auto nw = pos_store_list.size();
    batch_coord_dev_ptrs.resize(nw);
    for (int iw = 0; iw < nw; iw++)
    {
      auto& pos_store     = pos_store_list.getDowncastElement<OffloadCoordStore>(iw);
      batch_coord_dev_ptrs[iw] = pos_store.PosSoa.offload_pointer();
    }
    batch_coord_dev_ptrs.syncToDevice();
  }

  void returnResource(WorkspacePool& resource_bundle,
                       const RefListWithHead<PositionStore>& pos_store_list) const override
  {
    resource_bundle.returnWorkspace(pos_store_list.getDowncastHead<OffloadCoordStore>().batch_mem_handle_);
  }

  const auto& getBatchCoordDevPtrs() const { return batch_mem_handle_.fetchResource().batch_coord_dev_ptrs; }

private:
  SoaStorage<WorkFloatType, MCTraits::DIM, PageLockedMappedAllocator<WorkFloatType>> PosSoa;

  struct BatchCoordMem : public ReusableObject
  {
    SoaStorage<WorkFloatType, MCTraits::DIM, PageLockedMappedAllocator<WorkFloatType>> batch_new_pos;

    Vector<int, PageLockedMappedAllocator<int>> batch_accept_indices;

    Vector<WorkFloatType*, PageLockedMappedAllocator<WorkFloatType*>> batch_coord_dev_ptrs;

    BatchCoordMem() : ReusableObject("BatchCoordMem") {}

    BatchCoordMem(const BatchCoordMem&) : BatchCoordMem() {}

    void loadProposals(size_t nw, const std::vector<PointVec>& candidate_positions)
    {
      batch_new_pos.resize(nw);
      for (int iw = 0; iw < nw; iw++)
        batch_new_pos(iw) = -candidate_positions[iw];
    }

    std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<BatchCoordMem>(*this); }
  };

  WorkspaceHandle<BatchCoordMem> batch_mem_handle_;

  PositionSoaBuffer Coord_hostview;

  bool host_pos_dirty_ = false;

  bool is_batch_new_pos_ready;

  WallTimer& activePosSync_timer_;

  void scatterAcceptedToDevice(BatchCoordMem& batch_buffers,
                               int* restrict accepted_walker_index,
                               size_t accepted_updates,
                               size_t iat) const
  {
    auto* restrict batch_pos_ptr  = batch_buffers.batch_new_pos.data();
    auto* restrict batch_coord_dev_list_ptr = batch_buffers.batch_coord_dev_ptrs.data();
    const size_t coord_stride   = PosSoa.capacity();
    const size_t batch_pos_stride = batch_buffers.batch_new_pos.capacity();

    #pragma omp target teams distribute parallel for \
        map(always, to : accepted_walker_index[:accepted_updates])
    for (int i = 0; i < accepted_updates; i++)
    {
      const int iw           = accepted_walker_index[i];
      WorkFloatType* Coord_dev_ptr = batch_coord_dev_list_ptr[iw];
      for (int id = 0; id < MCTraits::DIM; id++)
        Coord_dev_ptr[iat + coord_stride * id] = -batch_pos_ptr[iw + batch_pos_stride * id];
    }
  }

  template<typename CoordBuffer>
  static void updateDeviceCopy(CoordBuffer& coord_buf)
  {
    WorkFloatType* data = coord_buf.data();
    #pragma omp target update to(data[0:coord_buf.capacity()*MCTraits::DIM])
  }

  void pushPositionsToDevice()
  {
    updateDeviceCopy(PosSoa);
    host_pos_dirty_ = false;
  }
};
}
#endif
