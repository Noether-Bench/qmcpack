


#include "ProbeParticleSet.h"
#include <algorithm>
#include <numeric>
#include "ConfigDefs.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/Distances/DistanceTableFactory.h"
#include "MCHamiltonians/IonPairJob.h"
#include "WorkspacePool.h"

namespace simlib
{

namespace
{
/// Sum of the proposal sizes over all members of the group.
size_t countProposedMoves(const RefList<const std::vector<ProbeParticleSet::PointVec>>& pos_deltas_list)
{
  return std::accumulate(pos_deltas_list.begin(), pos_deltas_list.end(), 0,
                         [](size_t sum, const std::vector<ProbeParticleSet::PointVec>& pos_deltas) {
                           return sum + pos_deltas.size();
                         });
}
} // namespace

struct VPBatchMem : public ReusableObject
{
  ProbeParticleSet::RefIndexVector batch_refIdx;

  VPBatchMem() : ReusableObject("VPBatchMem") {}

  VPBatchMem(const VPBatchMem&) : VPBatchMem() {}

  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<VPBatchMem>(*this); }
};

ProbeParticleSet::ProbeParticleSet(const ParticleSystem& p, size_t dist_table_limit) : ParticleSystem(p.getSystemCell())
{
  setLabel("virtual");

  setSpinorMode(p.usesSpinor());

  assert(dist_table_limit <= p.countDistTables());
  if (dist_table_limit == 0)
    dist_table_limit = p.countDistTables();

  std::ostream silent_stream(nullptr);
  for (int i = 0; i < dist_table_limit; ++i)
  {
    size_t tid = PairwiseTables.size();
    auto& dt   = p.distanceTableFor(i);
    PairwiseTables.push_back(buildCrossDistanceTableAB(dt.get_source_particles(), objectLabel, silent_stream));
    if (dt.getTableFlags() & DistTableMode::VP_FULL_TABLE_HOST)
      PairwiseTables[tid]->setTableFlags(DistTableMode::VP_FULL_TABLE_HOST);
    run_debug() << "  ... ProbeParticleSet::ProbeParticleSet Create OrbValueBlock #" << tid << " "
                << PairwiseTables[tid]->displayName() << std::endl;
  }
}

void ProbeParticleSet::resize(const size_t particle_tally)
{
  TotalCount = particle_tally;
  R.resize(particle_tally);
  if (usesSpinor())
    spin_moves.resize(particle_tally);
  position_store_->resize(particle_tally);
}

ProbeParticleSet::~ProbeParticleSet() = default;

void ProbeParticleSet::registerResources(WorkspacePool& resource_bundle) const
{
  resource_bundle.registerWorkspace(std::make_unique<VPBatchMem>());
  ParticleSystem::registerResources(resource_bundle);
}

void ProbeParticleSet::borrowResource(WorkspacePool& resource_bundle,
                                         const RefListWithHead<ProbeParticleSet>& vp_group)
{
  auto& virtual_particle_head          = vp_group.getHead();
  virtual_particle_head.batch_mem_handle_ = resource_bundle.borrowWorkspace<VPBatchMem>();

  auto particle_sets = RefVectorWithHeadParticleSet(vp_group);
  ParticleSystem::borrowResource(resource_bundle, particle_sets);
}

void ProbeParticleSet::returnResource(WorkspacePool& resource_bundle,
                                         const RefListWithHead<ProbeParticleSet>& vp_group)
{
  resource_bundle.returnWorkspace(vp_group.getHead().batch_mem_handle_);
  auto particle_sets = RefVectorWithHeadParticleSet(vp_group);
  ParticleSystem::returnResource(resource_bundle, particle_sets);
}

ProbeParticleSet::RefIndexVector& ProbeParticleSet::getBatchRefIdx()
{
  return batch_mem_handle_.fetchResource().batch_refIdx;
}

const ProbeParticleSet::RefIndexVector& ProbeParticleSet::getBatchRefIdx() const
{
  return batch_mem_handle_.fetchResource().batch_refIdx;
}

const RefListWithHead<const SeparationTableAB> ProbeParticleSet::gatherDistTableRefs(
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    int id)
{
  RefListWithHead<const SeparationTableAB> sep_tables(vp_group.getHead().getCrossDistTable(id));
  sep_tables.reserve(vp_group.size());
  for (const ProbeParticleSet& vp : vp_group)
  {
    const auto& dist_table_ref = vp.getCrossDistTable(id);
    sep_tables.push_back(dist_table_ref);
  }
  return sep_tables;
}

RefListWithHead<const PositionStore> ProbeParticleSet::gatherCoordsRefs(
    const RefListWithHead<const ProbeParticleSet>& vp_group)
{
  RefListWithHead<const PositionStore> pos_store_list(vp_group.getHead().getPosStore());
  pos_store_list.reserve(vp_group.size());
  for (const ProbeParticleSet& vp : vp_group)
    pos_store_list.push_back(vp.getPosStore());
  return pos_store_list;
}

const std::vector<MCTraits::PointVec> ProbeParticleSet::gatherVPPositions(
    const RefListWithHead<const ProbeParticleSet>& vp_group)
{
  std::vector<MCTraits::PointVec> pos_store_list;
  for (const ProbeParticleSet& vp : vp_group)
    for (int iat = 0; iat < vp.particleCount(); iat++)
      pos_store_list.push_back(vp.R[iat]);

  return pos_store_list;
}

void ProbeParticleSet::batchUpdateDistTables(const RefListWithHead<ProbeParticleSet>& vp_group)
{
  auto& virtual_particle_head = vp_group.getHead();
  std::for_each(vp_group.begin(), vp_group.end(),
                [](ProbeParticleSet& vp) { vp.position_store_->setAllPositions(vp.R); });

  auto& dts = virtual_particle_head.PairwiseTables;
  for (ProbeParticleSet& vp : vp_group)
    for (size_t i = 0; i < dts.size(); ++i)
      if (dts[i]->getTableFlags() & DistTableMode::VP_FULL_TABLE_HOST)
        vp.PairwiseTables[i]->tally_walker_energies(vp);
}

void ProbeParticleSet::proposeMoves(const ParticleSystem& anchor_particle_set,
                                   int jel,
                                   const std::vector<PointVec>& pos_deltas,
                                   bool is_spherical_region,
                                   int iat)
{
  if (is_spherical_region && iat < 0)
    throw std::runtime_error(
        "ProbeParticleSet::proposeMoves is invoked incorrectly, the flag is_spherical_region=true requires iat specified!");
  sphericalQuadrature      = is_spherical_region;
  basePS         = anchor_particle_set;
  refParticleIndex       = jel;
  refSourceParticleIndex = iat;

  resize(pos_deltas.size());
  for (size_t ivp = 0; ivp < R.size(); ivp++)
    R[ivp] = anchor_particle_set.R[jel] + pos_deltas[ivp];
  if (anchor_particle_set.usesSpinor())
    for (size_t ivp = 0; ivp < R.size(); ivp++)
      spin_moves[ivp] = anchor_particle_set.spin_moves[jel];
  update();
}

void ProbeParticleSet::proposeMovesWithSpin(const ParticleSystem& anchor_particle_set,
                                           int jel,
                                           const std::vector<PointVec>& pos_deltas,
                                           const std::vector<WorkFloatType>& spin_deltas,
                                           bool is_spherical_region,
                                           int iat)
{
  assert(anchor_particle_set.usesSpinor());
  if (is_spherical_region && iat < 0)
    throw std::runtime_error(
        "ProbeParticleSet::proposeMovesWithSpin is invoked incorrectly, the flag is_spherical_region=true requires iat specified!");
  sphericalQuadrature      = is_spherical_region;
  basePS         = anchor_particle_set;
  refParticleIndex       = jel;
  refSourceParticleIndex = iat;

  resize(pos_deltas.size());
  assert(pos_deltas.size() == spin_deltas.size());
  for (size_t ivp = 0; ivp < R.size(); ivp++)
  {
    R[ivp]     = anchor_particle_set.R[jel] + pos_deltas[ivp];
    spin_moves[ivp] = anchor_particle_set.spin_moves[jel] + spin_deltas[ivp];
  }
  update();
}

void ProbeParticleSet::batchProposeMoves(const RefListWithHead<ProbeParticleSet>& vp_group,
                                      const RefListWithHead<ParticleSystem>& ref_pset_list,
                                      const RefList<const std::vector<PointVec>>& pos_deltas_list,
                                      const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                      bool is_spherical_region)
{
  auto& virtual_particle_head    = vp_group.getHead();
  virtual_particle_head.sphericalQuadrature = is_spherical_region;
  virtual_particle_head.basePS    = ref_pset_list.getHead();

  const size_t vp_total = countProposedMoves(pos_deltas_list);
  auto& batch_refIdx = virtual_particle_head.getBatchRefIdx();
  batch_refIdx.resize(vp_total);

  size_t ivp = 0;
  for (int iw = 0; iw < vp_group.size(); iw++)
  {
    ProbeParticleSet& vp(vp_group[iw]);
    const std::vector<PointVec>& pos_deltas(pos_deltas_list[iw]);
    const IonPairJob<WorkFloatType>& job(nlpp_job_list[iw]);

    vp.sphericalQuadrature      = is_spherical_region;
    vp.basePS         = ref_pset_list[iw];
    vp.refParticleIndex       = job.electron_slot;
    vp.refSourceParticleIndex = job.ion_ordinal;

    vp.resize(pos_deltas.size());
    const ParticleSystem& anchor = ref_pset_list[iw];
    const auto& anchor_pos       = anchor.R[vp.refParticleIndex];
    for (size_t k = 0; k < vp.R.size(); k++)
      vp.R[k] = anchor_pos + pos_deltas[k];
    if (virtual_particle_head.usesSpinor())
      for (size_t k = 0; k < vp.R.size(); k++)
        vp.spin_moves[k] = anchor.spin_moves[vp.refParticleIndex];
    for (size_t k = 0; k < vp.R.size(); k++)
      batch_refIdx[ivp++] = vp.refParticleIndex;
  }
  assert(ivp == vp_total);

  batch_refIdx.syncToDevice();
  batchUpdateDistTables(vp_group);
}

void ProbeParticleSet::batchProposeMovesWithSpin(const RefListWithHead<ProbeParticleSet>& vp_group,
                                              const RefListWithHead<ParticleSystem>& ref_pset_list,
                                              const RefList<const std::vector<PointVec>>& pos_deltas_list,
                                              const RefList<const std::vector<WorkFloatType>>& spin_deltas_list,
                                              const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                              bool is_spherical_region)
{
  auto& virtual_particle_head = vp_group.getHead();
  if (!virtual_particle_head.usesSpinor())
    throw std::runtime_error(
        "ProbeParticleSet::batchProposeMovesWithSpin should not be called if particle sets aren't spionor types");
  virtual_particle_head.sphericalQuadrature = is_spherical_region;
  virtual_particle_head.basePS    = ref_pset_list.getHead();

  const size_t vp_total = countProposedMoves(pos_deltas_list);
  auto& batch_refIdx = virtual_particle_head.getBatchRefIdx();
  batch_refIdx.resize(vp_total);

  size_t ivp = 0;
  for (int iw = 0; iw < vp_group.size(); iw++)
  {
    ProbeParticleSet& vp(vp_group[iw]);
    const std::vector<PointVec>& pos_deltas(pos_deltas_list[iw]);
    const std::vector<WorkFloatType>& spin_deltas(spin_deltas_list[iw]);
    const IonPairJob<WorkFloatType>& job(nlpp_job_list[iw]);

    vp.sphericalQuadrature      = is_spherical_region;
    vp.basePS         = ref_pset_list[iw];
    vp.refParticleIndex       = job.electron_slot;
    vp.refSourceParticleIndex = job.ion_ordinal;

    vp.resize(pos_deltas.size());
    assert(pos_deltas.size() == spin_deltas.size());
    const auto& anchor_pos  = ref_pset_list[iw].R[vp.refParticleIndex];
    const auto& anchor_spin = ref_pset_list[iw].spin_moves[vp.refParticleIndex];
    for (size_t k = 0; k < vp.R.size(); k++)
    {
      vp.R[k]          = anchor_pos + pos_deltas[k];
      vp.spin_moves[k] = anchor_spin + spin_deltas[k];
    }
    for (size_t k = 0; k < vp.R.size(); k++, ivp++)
      batch_refIdx[ivp] = vp.refParticleIndex;
  }
  assert(ivp == vp_total);

  batch_refIdx.syncToDevice();
  batchUpdateDistTables(vp_group);
}

}
