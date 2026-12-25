

#ifndef SIMLIB_PROBE_PARTICLESET_H
#define SIMLIB_PROBE_PARTICLESET_H

#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"
#include <WorkspaceHandle.h>
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
class PseudoCoreComponent;
template<typename T>
struct IonPairJob;
struct VPBatchMem;

class ProbeParticleSet : public ParticleSystem
{
public:
  using RefIndexVector = Vector<int, PageLockedMappedAllocator<int>>;

private:
  bool sphericalQuadrature;
  WorkspaceHandle<VPBatchMem> batch_mem_handle_;

  RefIndexVector& getBatchRefIdx();

  NullableRef<const ParticleSystem> basePS;

  void resize(const size_t particle_tally);

  static void batchUpdateDistTables(const RefListWithHead<ProbeParticleSet>& vp_group);

public:
  int refParticleIndex;
  int refSourceParticleIndex;

  const ParticleSystem& getBasePS() const { return basePS.value(); }

  inline bool isSphericalQuadrature() const { return sphericalQuadrature; }

  const RefIndexVector& getBatchRefIdx() const;

  ProbeParticleSet(const ParticleSystem& p, size_t dist_table_limit = 0);

  ~ProbeParticleSet();

  void registerResources(WorkspacePool& resource_bundle) const;
  static void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ProbeParticleSet>& vp_group);
  static void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ProbeParticleSet>& vp_group);

  void proposeMoves(const ParticleSystem& anchor_particle_set,
                 int jel,
                 const std::vector<PointVec>& pos_deltas,
                 bool is_spherical_region = false,
                 int iat     = -1);

  inline size_t particleCount() const { return TotalCount; }
  static const RefListWithHead<const SeparationTableAB> gatherDistTableRefs(
      const RefListWithHead<const ProbeParticleSet>& vp_group,
      int id);
  static RefListWithHead<const PositionStore> gatherCoordsRefs(
      const RefListWithHead<const ProbeParticleSet>& vp_group);
  static const std::vector<MCTraits::PointVec> gatherVPPositions(
      const RefListWithHead<const ProbeParticleSet>& vp_group);
  void proposeMovesWithSpin(const ParticleSystem& anchor_particle_set,
                         int jel,
                         const std::vector<PointVec>& pos_deltas,
                         const std::vector<WorkFloatType>& spin_deltas,
                         bool is_spherical_region = false,
                         int iat     = -1);

  static void batchProposeMoves(const RefListWithHead<ProbeParticleSet>& vp_group,
                           const RefListWithHead<ParticleSystem>& particle_sets,
                           const RefList<const std::vector<PointVec>>& pos_deltas_list,
                           const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                           bool is_spherical_region);

  static void batchProposeMovesWithSpin(const RefListWithHead<ProbeParticleSet>& vp_group,
                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                   const RefList<const std::vector<PointVec>>& pos_deltas_list,
                                   const RefList<const std::vector<WorkFloatType>>& spin_deltas_list,
                                   const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                   bool is_spherical_region);

  static RefListWithHead<ParticleSystem> RefVectorWithHeadParticleSet(
      const RefListWithHead<ProbeParticleSet>& vp_group)
  {
    RefListWithHead<ParticleSystem> reference_collection(vp_group.getHead());
    reference_collection.reserve(reference_collection.size());
    for (ProbeParticleSet& vp : vp_group)
      reference_collection.push_back(vp);
    return reference_collection;
  }

  static size_t countProbeSets(const RefListWithHead<const ProbeParticleSet>& vp_group)
  {
    size_t vp_total = 0;
    for (const ProbeParticleSet& vp : vp_group)
      vp_total += vp.particleCount();
    return vp_total;
  }

  static size_t countProbeSets(const RefListWithHead<ProbeParticleSet>& vp_group)
  {
    size_t vp_total = 0;
    for (const ProbeParticleSet& vp : vp_group)
      vp_total += vp.particleCount();
    return vp_total;
  }
};
}
#endif
