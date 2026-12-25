

#include <numeric>
#include <iomanip>
#include <stdexcept>
#ifndef NDEBUG
#include <typeinfo>
#endif
#include "ParticleSystem.h"
#include "SpatialSets/PositionStoreBuilder.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "SpatialSets/Distances/DistanceTableFactory.h"
#include "FarField/FourierDensity.h"
#include "MiscTools/IterHelpers.h"
#include "MiscTools/DefaultRng.h"
#include "ParticleCommon/RandomFillerGlobal.h"
#include "WorkspacePool.h"

namespace simlib
{
using WP = WalkerSlots::SlotIndex;

enum ParticleTimerId
{
  Timer_proposeMove,
  Timer_endSingleMoves,
  Timer_commit,
  Timer_restore,
  Timer_refresh
};

struct ParticleBatchBuffers : public ReusableObject
{
  ParticleSystem::ParticleCoordList trial_positions;
  ParticleSystem::ParticleRealList trial_spins;
  ParticleSystem::ParticleCoordList backup_positions;
  ParticleSystem::ParticleRealList backup_spins;
  std::vector<bool> reverted_flags;
  bool full_move_in_progress = false;

  ParticleBatchBuffers() : ReusableObject("ParticleBatchBuffers") {}

  ParticleBatchBuffers(const ParticleBatchBuffers&) : ParticleBatchBuffers() {}

  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<ParticleBatchBuffers>(*this); }
};

static const TimerLabelList_t<ParticleTimerId> makeTimerLabels(std::string& obj_name)
{
  return {{Timer_proposeMove, "ParticleSystem:" + obj_name + "::computeNewPosDT"},
          {Timer_endSingleMoves, "ParticleSystem:" + obj_name + "::endSingleMoves"},
          {Timer_commit, "ParticleSystem:" + obj_name + "::commitMove"},
          {Timer_restore, "ParticleSystem:" + obj_name + "::restoreWalker"},
          {Timer_refresh, "ParticleSystem:" + obj_name + "::update"}};
}

ParticleSystem::ParticleSystem(const CellGeometry& cell_spec, const PositionStoreKind kind)
    : domain_class(classical_domain),
      PropertyStore(0, 0, 1, WP::PROPERTY_CAP),
      supercell_(cell_spec),
      uniform_mass_(true),
      spinor_mode_(false),
      active_particle_(-1),
      active_spin_value_(0.0),
      myTimerSet(getGlobalRegistry(), makeTimerLabels(objectLabel), timer_level_mid),
      myTwistVector(0.0),
      ParentLabel("0"),
      TotalCount(0),
      group_bounds_(std::make_shared<Vector<int, MappedAllocator<int>>>()),
      position_store_(createPositionStore(kind))
{ setupPropertyNames(); }

ParticleSystem::ParticleSystem(const ParticleSystem& p)
    : PropertyStore(p.PropertyStore),
      step_counter(p.step_counter),
      supercell_(p.supercell_),
      uniform_mass_(true),
      spinor_mode_(false),
      active_particle_(-1),
      active_spin_value_(0.0),
      species_table_(p.speciesRegistry()),
      myTimerSet(getGlobalRegistry(), makeTimerLabels(objectLabel), timer_level_mid),
      myTwistVector(0.0),
      ParentLabel(p.sourceSetName()),
      group_bounds_(p.group_bounds_),
      position_store_(p.position_store_->makeReplica())
{
  assignDomain(p.domain_class);

  resize(p.particleCount());
  R.coord_frame   = p.R.coord_frame;
  R          = p.R;
  spin_moves      = p.spin_moves;
  SpeciesIndex    = p.SpeciesIndex;
  spinor_mode_ = p.spinor_mode_;

  group_masses_ = p.group_masses_;
  Z              = p.Z;
  objectLabel              = p.displayName();
  PropertyTable.Labels  = p.PropertyTable.Labels;
  PropertyTable.Entries = p.PropertyTable.Entries;
  CollectedValues        = p.CollectedValues;
  for (int i = 0; i < p.PairwiseTables.size(); ++i)
    attachDistTable(p.PairwiseTables[i]->get_source_particles(), p.PairwiseTables[i]->getTableFlags());

  if (p.struct_factor_ptr_)
    struct_factor_ptr_ = std::make_unique<FourierDensity>(*p.struct_factor_ptr_);
  myTwistVector = p.myTwistVector;

  G = p.G;
  L = p.L;
}

ParticleSystem::~ParticleSystem() = default;

void ParticleSystem::create(const std::vector<int>& group_counts)
{
  auto& species_boundaries(*group_bounds_);
  species_boundaries.resize(group_counts.size() + 1);
  species_boundaries[0] = 0;
  for (int is = 0; is < group_counts.size(); is++)
    species_boundaries[is + 1] = species_boundaries[is] + group_counts[is];
  species_boundaries.syncToDevice();
  const size_t total_particles = species_boundaries[group_counts.size()];
  resize(total_particles);
  TotalCount = total_particles;
  int loc  = 0;
  for (int i = 0; i < group_counts.size(); i++)
    for (int j = 0; j < group_counts[i]; j++, loc++)
      SpeciesIndex[loc] = i;
}

void ParticleSystem::assignDomain(domain_kinds new_domain)
{
  if (isValidDomain(new_domain))
    domain_class = new_domain;
  else
    throw std::runtime_error("ParticleSystem::assignDomain\n  input quantum domain is not valid for particles");
}

void ParticleSystem::rebuildGroups()
{
  const int num_species_held = species_table_.particleCount();
  if (num_species_held == 0 && displayName() != "empty")
  {
    throw std::runtime_error("ParticleSystem::rebuildGroups() Failed. No species exisits");
  }
  int attr_count = species_table_.numAttributes();
  int charge_slot = species_table_.registerAttribute("charge_unit_set");
  if (attr_count == charge_slot)
  {
    run_log() << " Missing charge attribute of the SpeciesRegistry " << objectLabel << " species_set" << std::endl;
    run_log() << " Assume neutral particles Z=0.0 " << std::endl;
    for (int ig = 0; ig < num_species_held; ig++)
      species_table_(charge_slot, ig) = 0.0;
  }
  for (int iat = 0; iat < Z.size(); iat++)
    Z[iat] = species_table_(charge_slot, SpeciesIndex[iat]);
  attr_count        = species_table_.numAttributes();
  int mass_slot = species_table_.registerAttribute("mass_unit_set");
  if (mass_slot == attr_count)
  {
    for (int ig = 0; ig < num_species_held; ig++)
      species_table_(mass_slot, ig) = 1.0;
  }
  uniform_mass_ = true;
  double m0  = species_table_(mass_slot, 0);
  for (int ig = 1; ig < num_species_held; ig++)
    uniform_mass_ &= (species_table_(mass_slot, ig) == m0);
  if (uniform_mass_)
    run_log() << "  All the species have the same mass " << m0 << std::endl;
  else
    run_log() << "  Distinctive masses for each species " << std::endl;
  group_masses_.resize(num_species_held);
  for (auto ig = 0; ig < num_species_held; ig++)
    group_masses_[ig] = species_table_(mass_slot, ig);

  int group_size_attr = species_table_.registerAttribute("group_size_attr");
  for (int ig = 0; ig < num_species_held; ++ig)
    species_table_(group_size_attr, ig) = species_population(ig);

  for (int iat = 0; iat < SpeciesIndex.size(); iat++)
    assert(SpeciesIndex[iat] < num_species_held);
}

void ParticleSystem::scatterAroundSource(const ParticleSystem& src)
{
  const SpeciesRegistry& src_species(src.speciesRegistry());
  SpeciesRegistry& own_species(speciesRegistry());
  int src_charge_attr_idx = src_species.lookupAttribute("charge_unit_set");
  int src_group_size_attr_idx = src_species.lookupAttribute("group_size_attr");
  int charge_attr_idx   = own_species.registerAttribute("charge_unit_set");
  int group_size_attr_idx    = own_species.registerAttribute("group_size_attr");
  int src_count          = src.particleCount();
  int ParticleNum         = particleCount();
  int target_species_count    = own_species.TotalCount;
  int src_species_count = src_species.TotalCount;
  std::vector<int> Zat, spec_charge, SpeciesCount, src_group_counts, next_electron_index;
  Zat.resize(src_count);
  spec_charge.resize(src_species_count);
  SpeciesCount.resize(target_species_count);
  next_electron_index.resize(target_species_count);
  src_group_counts.resize(src_species_count);
  for (int species_idx = 0; species_idx < src_species_count; species_idx++)
  {
    spec_charge[species_idx]         = (int)round(src_species(src_charge_attr_idx, species_idx));
    src_group_counts[species_idx] = (int)round(src_species(src_group_size_attr_idx, species_idx));
  }
  for (int species_idx = 0; species_idx < target_species_count; species_idx++)
  {
    SpeciesCount[species_idx] = (int)round(own_species(group_size_attr_idx, species_idx));
    next_electron_index[species_idx]    = first(species_idx);
  }
  int total_charge = 0;
  for (int iat = 0; iat < src_count; iat++)
    total_charge += Zat[iat] = spec_charge[src.SpeciesIndex[iat]];
  run_log() << "  Total ion charge_unit_set    = " << total_charge << std::endl;
  total_charge -= ParticleNum;
  run_log() << "  Total system charge_unit_set = " << total_charge << std::endl;
  int species_cursor = 0;
  int species_left = target_species_count;
  std::vector<PointVec> normal_samples(ParticleNum);
  fillGaussianGlobal(normal_samples);
  for (int iat = 0; iat < src_count; iat++)
  {
    int z = Zat[iat];
    while (z > 0 && species_left)
    {
      int sp = species_cursor++ % target_species_count;
      if (SpeciesCount[sp])
      {
        SpeciesCount[sp]--;
        z--;
        int electron_particles = next_electron_index[sp]++;
        run_log() << "  Assigning " << (sp ? "down" : "up  ") << " electron " << electron_particles << " to ion " << iat
                  << " with charge " << z << std::endl;
        double reach_dist = 0.5 * std::sqrt((double)Zat[iat]);
        R[electron_particles]       = src.R[iat] + reach_dist * normal_samples[electron_particles];
      }
      else
        species_left--;
    }
  }
  int ion = 0;
  for (int sp = 0; sp < target_species_count; sp++)
  {
    for (int ie = 0; ie < SpeciesCount[sp]; ie++)
    {
      int iat       = ion++ % src_count;
      double reach_dist = std::sqrt((double)Zat[iat]);
      int electron_particles      = next_electron_index[sp]++;
      R[electron_particles]       = src.R[iat] + reach_dist * normal_samples[electron_particles];
    }
  }
}

void ParticleSystem::print(std::ostream& os, const size_t print_limit) const
{
  os << "  ParticleSystem '" << displayName() << "' contains " << TotalCount << " particles : ";
  if (auto& species_boundaries(*group_bounds_); species_boundaries.size() > 0)
    for (int i = 0; i < species_boundaries.size() - 1; i++)
      os << " " << species_table_.speciesLabelList[i] << "(" << species_boundaries[i + 1] - species_boundaries[i] << ")";
  os << std::endl << std::endl;

  const size_t print_count = (!(print_limit == 0) ? (std::min(TotalCount, print_limit)) : (TotalCount));

  for (int i = 0; i < print_count; i++)
  {
    os << "    " << species_table_.speciesLabelList[SpeciesIndex[i]] << R[i] << std::endl;
  }
  if (print_count < TotalCount)
  {
    os << "    (... and " << (TotalCount - print_count) << " more particle positions ...)" << std::endl;
  }
  os << std::endl;

  for (const std::string& table_info_stream : pairwiseTableDescriptions)
    os << table_info_stream;
  os << std::endl;
}

bool ParticleSystem::get(std::ostream& is) const { return true; }
bool ParticleSystem::put(std::istream& is) { return true; }
void ParticleSystem::reset() { run_log() << "<<<< going to set properties >>>> " << std::endl; }

bool ParticleSystem::put(xmlNodePtr cur) { return true; }

int ParticleSystem::attachDistTable(const ParticleSystem& table_source_set, DistTableMode modes)
{
  if (objectLabel == "none" || table_source_set.displayName() == "none")
    throw std::runtime_error("ParticleSystem::attachDistTable needs proper names for both emitter and target particle sets.");

  int tid;
  std::map<std::string, int>::iterator tit(myPairwiseTableMap.find(table_source_set.displayName()));
  if (tit == myPairwiseTableMap.end())
  {
    std::ostringstream table_info_stream;
    tid = PairwiseTables.size();
    if (objectLabel == table_source_set.displayName())
      PairwiseTables.push_back(buildSelfDistanceTable(*this, table_info_stream));
    else
      PairwiseTables.push_back(buildCrossDistanceTableAB(table_source_set, objectLabel, table_info_stream));
    pairwiseTableDescriptions.push_back(table_info_stream.str());
    myPairwiseTableMap[table_source_set.displayName()] = tid;
    run_debug() << "  ... ParticleSystem::attachDistTable Create OrbValueBlock #" << tid << " " << PairwiseTables[tid]->displayName()
                << std::endl;
  }
  else
  {
    tid = (*tit).second;
    run_debug() << "  ... ParticleSystem::attachDistTable Reuse OrbValueBlock #" << tid << " " << PairwiseTables[tid]->displayName() << std::endl;
  }

  PairwiseTables[tid]->setTableFlags(PairwiseTables[tid]->getTableFlags() | modes);

  run_log().flush();
  return tid;
}

const SeparationTableAA& ParticleSystem::getSelfDistTable(int table_index) const
{ return dynamic_cast<SeparationTableAA&>(*PairwiseTables[table_index]); }

const SeparationTableAB& ParticleSystem::getCrossDistTable(int table_index) const
{ return dynamic_cast<SeparationTableAB&>(*PairwiseTables[table_index]); }

void ParticleSystem::update(bool skipFourier)
{
  ScopedWallTimer refresh_scope(myTimerSet[Timer_refresh]);

  position_store_->setAllPositions(R);
  for (int i = 0; i < PairwiseTables.size(); i++)
    PairwiseTables[i]->tally_walker_energies(*this);
  if (!skipFourier && struct_factor_ptr_)
    struct_factor_ptr_->refreshAllFactors(*this);

  active_particle_ = -1;
}

void ParticleSystem::batch_refresh(const RefListWithHead<ParticleSystem>& particle_sets, bool skipFourier)
{
  auto& p_head = particle_sets.getHead();
  ScopedWallTimer refresh_scope(p_head.myTimerSet[Timer_refresh]);

  for (ParticleSystem& particle_set : particle_sets)
    particle_set.position_store_->setAllPositions(particle_set.R);

  auto& dts = p_head.PairwiseTables;
  for (int i = 0; i < dts.size(); ++i)
  {
    const auto sep_tables(gatherDistTableRefs(particle_sets, i));
    dts[i]->batch_evaluate(sep_tables, particle_sets);
  }

  if (!skipFourier && p_head.struct_factor_ptr_)
    for (int iw = 0; iw < particle_sets.size(); iw++)
      particle_sets[iw].struct_factor_ptr_->refreshAllFactors(particle_sets[iw]);
}

void ParticleSystem::proposeMove(IntIndex iat, const ParticlePoint& pair_displacements, bool may_commit)
{
  active_particle_     = iat;
  active_position_      = R[iat] + pair_displacements;
  active_spin_value_ = spin_moves[iat];
  proposeDistTables(iat, active_position_, may_commit);
}

void ParticleSystem::proposeSpinMove(IntIndex iat, const ParticlePoint& pair_displacements, const ScalarReal& spin_move_amount)
{
  proposeMove(iat, pair_displacements);
  active_spin_value_ += spin_move_amount;
}

template<OffsetKind CT>
void ParticleSystem::batch_proposeMove(const RefListWithHead<ParticleSystem>& particle_sets,
                              IntIndex iat,
                              const MoveOffsets<CT>& step_offsets,
                              NullableRef<std::vector<bool>> move_valid_flags)
{
  batch_proposeMove(particle_sets, iat, step_offsets.position_keys, move_valid_flags);
  if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
    batch_stageSpinMove(particle_sets, iat, step_offsets.spin_moves);
}

void ParticleSystem::batch_proposeMove(const RefListWithHead<ParticleSystem>& particle_sets,
                              IntIndex iat,
                              const std::vector<ParticlePoint>& step_offsets,
                              NullableRef<std::vector<bool>> move_valid_flags)
{
  const size_t nw = particle_sets.size();
  assert(nw == step_offsets.size());
  const auto& sim_cell = particle_sets.getHead().supercell_.cellLattice();
  std::vector<ParticlePoint> candidate_positions(nw);

  for (ParticleSystem& p : particle_sets)
  {
    p.active_particle_   = iat;
    p.active_spin_value_ = p.spin_moves[iat];
  }
  for (int iw = 0; iw < particle_sets.size(); iw++)
  {
    auto& p                 = particle_sets[iw];
    candidate_positions[iw] = p.active_position_ = p.R[iat] + step_offsets[iw];
  }

  if (move_valid_flags)
  {
    std::vector<bool>& valid(move_valid_flags.value());
    assert(nw == valid.size());
    if (sim_cell.explicitly_given)
      for (int iw = 0; iw < nw; iw++)
        valid[iw] = sim_cell.isInCell(sim_cell.toLattice(candidate_positions[iw]));
    else
      for (int iw = 0; iw < nw; iw++)
        valid[iw] = true;
  }

  batch_proposeDistTables(particle_sets, candidate_positions, iat);
}

void ParticleSystem::batch_stageSpinMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                  IntIndex iat,
                                  const std::vector<ScalarReal>& spin_steps)
{
  for (int iw = 0; iw < particle_sets.size(); iw++)
    particle_sets[iw].active_spin_value_ = particle_sets[iw].spin_moves[iat] + spin_steps[iw];
}

namespace
{
template<typename Visit>
void forEachTableCohort(const RefListWithHead<ParticleSystem>& particle_sets, Visit&& visit)
{
  const int dist_table_total = particle_sets.getHead().countDistTables();
  for (int i = 0; i < dist_table_total; ++i)
    visit(i, ParticleSystem::gatherDistTableRefs(particle_sets, i));
}

#ifndef NDEBUG
void validateCohortTopology(const RefListWithHead<ParticleSystem>& particle_sets)
{
  const ParticleSystem& lead_member        = particle_sets.getHead();
  const size_t particle_population       = lead_member.particleCount();
  const size_t dist_table_count = lead_member.countDistTables();
  const auto coords_kind       = lead_member.getPosStore().getStoreKind();
  const bool struct_factor_on  = lead_member.hasStructFactor();
  for (const ParticleSystem& particle_set : particle_sets)
  {
    if (particle_set.getPosStore().getStoreKind() != coords_kind || particle_set.hasStructFactor() != struct_factor_on ||
        particle_set.countDistTables() != dist_table_count || particle_set.particleCount() != particle_population)
      throw std::runtime_error("All-particle transaction cohort topology does not match the resource leader.");
    for (size_t idt = 0; idt < dist_table_count; ++idt)
    {
      const SeparationTable& head_dist_table = lead_member.distanceTableFor(idt);
      const SeparationTable& walker_dist_table = particle_set.distanceTableFor(idt);
      if (typeid(walker_dist_table) != typeid(head_dist_table))
        throw std::runtime_error("All-particle transaction distance-table types do not match.");
      if (walker_dist_table.source_spec() != head_dist_table.source_spec())
        throw std::runtime_error("All-particle transaction distance-table emitter dimensions do not match.");
      if (walker_dist_table.getTableFlags() != head_dist_table.getTableFlags())
        throw std::runtime_error("All-particle transaction distance-table modes do not match.");
    }
  }
}
#endif
}

template<OffsetKind CT>
void ParticleSystem::batch_proposeFullMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                          const MoveOffsets<CT>& move_offsets,
                                          std::vector<bool>& move_valid_flags)
{
  const size_t walker_population = particle_sets.size();
  assert(walker_population > 0 && "All-particle transaction cohort must not be empty.");
  ParticleSystem& p_head      = particle_sets.getHead();
  const size_t particle_population = p_head.particleCount();
#ifndef NDEBUG
  validateCohortTopology(particle_sets);

  if (move_offsets.position_keys.size() != particle_population * walker_population)
    throw std::runtime_error("Flattened all-particle displacement count does not match the cohort.");
  if (move_valid_flags.size() != particle_population * walker_population)
    throw std::runtime_error("Flattened all-particle validity count does not match the cohort.");
  if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
    if (move_offsets.spin_moves.size() != particle_population * walker_population)
      throw std::runtime_error("Flattened all-particle spin displacement count does not match the cohort.");

  for (size_t iw = 0; iw < walker_population; ++iw)
  {
    if (particle_sets[iw].getActiveParticle() != -1)
      throw std::runtime_error("Cannot start an all-particle transaction with an active particle.");
    if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
      if (particle_sets[iw].spin_moves.size() != particle_population)
        throw std::runtime_error("All-particle transaction spin counts do not match.");
  }
#endif

  ParticleBatchBuffers& batch_buffers = p_head.batch_mem_handle_.fetchResource();
  if (batch_buffers.full_move_in_progress)
    throw std::runtime_error("Cannot start an all-particle transaction before resolving the earlier one.");

  ParticleCoordList& trial_positions = batch_buffers.trial_positions;
  trial_positions.resize(particle_population * walker_population);
  batch_buffers.backup_positions.resize(particle_population * walker_population);
  batch_buffers.backup_spins.resize(particle_population * walker_population);
  if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
    batch_buffers.trial_spins.resize(particle_population * walker_population);
  else
    batch_buffers.trial_spins.clear();

  for (size_t iw = 0; iw < walker_population; ++iw)
  {
    const auto& sim_cell = particle_sets[iw].supercell_.cellLattice();
    for (size_t ip = 0; ip < particle_population; ++ip)
    {
      const size_t packed_index            = ip * walker_population + iw;
      batch_buffers.backup_positions[packed_index] = particle_sets[iw].R[ip];
      batch_buffers.backup_spins[packed_index]     = particle_sets[iw].spin_moves[ip];
      trial_positions[packed_index]     = particle_sets[iw].R[ip] + move_offsets.position_keys[packed_index];
      move_valid_flags[packed_index] =
          !sim_cell.explicitly_given || sim_cell.isInCell(sim_cell.toLattice(trial_positions[packed_index]));

      if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
        batch_buffers.trial_spins[packed_index] = particle_sets[iw].spin_moves[ip] + move_offsets.spin_moves[packed_index];
    }
  }

  for (size_t iw = 0; iw < walker_population; ++iw)
    for (size_t ip = 0; ip < particle_population; ++ip)
    {
      const size_t packed_index = ip * walker_population + iw;
      if (move_valid_flags[packed_index])
      {
        particle_sets[iw].R[ip] = trial_positions[packed_index];
        if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
          particle_sets[iw].spin_moves[ip] = batch_buffers.trial_spins[packed_index];
      }
    }

  batch_refresh(particle_sets, true);
  if (p_head.struct_factor_ptr_)
  {
    auto struct_factor_list = gatherStructFactorRefs(particle_sets);
    FourierDensity::batch_refreshAllFactors(struct_factor_list, particle_sets);
  }
  for (ParticleSystem& particle_set : particle_sets)
    particle_set.active_particle_ = -1;
  batch_buffers.full_move_in_progress = true;
}

bool ParticleSystem::proposeCheckedMove(IntIndex iat, const ParticlePoint& pair_displacements)
{
  active_particle_     = iat;
  active_position_      = R[iat] + pair_displacements;
  active_spin_value_ = spin_moves[iat];
  auto in_bounds    = true;
  auto& PeriodicCell    = supercell_.cellLattice();
  if (PeriodicCell.explicitly_given)
  {
    if (PeriodicCell.isOutsideCell(PeriodicCell.toLattice(pair_displacements)))
      in_bounds = false;
    else
    {
      ParticlePoint frac_pos = PeriodicCell.toLattice(active_position_);
      if (!PeriodicCell.isInCell(frac_pos))
        in_bounds = false;
    }
  }
  proposeDistTables(iat, active_position_, true);
  return in_bounds;
}

bool ParticleSystem::proposeCheckedSpinMove(IntIndex iat, const ParticlePoint& pair_displacements, const ScalarReal& spin_move_amount)
{
  bool in_bounds = proposeCheckedMove(iat, pair_displacements);
  active_spin_value_ += spin_move_amount;
  return in_bounds;
}

void ParticleSystem::proposeDistTables(IntIndex iat, const ParticlePoint& proposal_pos, bool may_commit)
{
  ScopedWallTimer propose_scope(myTimerSet[Timer_proposeMove]);

  for (int i = 0; i < PairwiseTables.size(); ++i)
    PairwiseTables[i]->move(*this, proposal_pos, iat, may_commit);
}

void ParticleSystem::batch_proposeDistTables(const RefListWithHead<ParticleSystem>& particle_sets,
                                             const std::vector<ParticlePoint>& candidate_positions,
                                             IntIndex iat,
                                             bool may_commit)
{
  ParticleSystem& p_head = particle_sets.getHead();
  ScopedWallTimer propose_scope(p_head.myTimerSet[Timer_proposeMove]);

  p_head.position_store_->batch_stageProposedPos(gatherCoordsRefs(particle_sets), iat, candidate_positions);

  forEachTableCohort(particle_sets, [&](int i, const RefListWithHead<SeparationTable>& sep_tables) {
    p_head.PairwiseTables[i]->batch_move(sep_tables, particle_sets, candidate_positions, iat, may_commit);
  });
}


bool ParticleSystem::proposeFullMove(const SampleConfig_t& current_walker, const ParticleCoordList& diffusion_displ, WorkFloatType dt)
{
  active_particle_  = -1;
  auto& PeriodicCell = supercell_.cellLattice();
  if (!(PeriodicCell.explicitly_given)) {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
      R[iat] = current_walker.R[iat] + dt * diffusion_displ[iat];
  } else {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
    {
      ParticlePoint pair_displacements(dt * diffusion_displ[iat]);
      if (PeriodicCell.isOutsideCell(PeriodicCell.toLattice(pair_displacements)))
        return false;
      ParticlePoint proposal_pos(current_walker.R[iat] + pair_displacements);
      if (!PeriodicCell.isInCell(PeriodicCell.toLattice(proposal_pos)))
        return false;
      R[iat] = proposal_pos;
    }
  }
  position_store_->setAllPositions(R);
  for (int i = 0; i < PairwiseTables.size(); i++)
    PairwiseTables[i]->tally_walker_energies(*this);
  if (struct_factor_ptr_)
    struct_factor_ptr_->refreshAllFactors(*this);
  return true;
}

bool ParticleSystem::proposeFullMove(const SampleConfig_t& current_walker,
                                       const ParticleCoordList& diffusion_displ,
                                       const std::vector<WorkFloatType>& dt)
{
  active_particle_  = -1;
  auto& PeriodicCell = supercell_.cellLattice();
  if (PeriodicCell.explicitly_given)
  {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
    {
      ParticlePoint pair_displacements(dt[iat] * diffusion_displ[iat]);
      if (PeriodicCell.isOutsideCell(PeriodicCell.toLattice(pair_displacements)))
        return false;
      ParticlePoint proposal_pos(current_walker.R[iat] + pair_displacements);
      if (!PeriodicCell.isInCell(PeriodicCell.toLattice(proposal_pos)))
        return false;
      R[iat] = proposal_pos;
    }
  }
  else
  {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
      R[iat] = current_walker.R[iat] + dt[iat] * diffusion_displ[iat];
  }
  position_store_->setAllPositions(R);
  for (int i = 0; i < PairwiseTables.size(); i++)
    PairwiseTables[i]->tally_walker_energies(*this);
  if (struct_factor_ptr_)
    struct_factor_ptr_->refreshAllFactors(*this);
  return true;
}

bool ParticleSystem::proposeFullMoveWithDrift(const SampleConfig_t& current_walker,
                                                const ParticleCoordList& log_grad,
                                                const ParticleCoordList& diffusion_displ,
                                                WorkFloatType dt)
{
  active_particle_  = -1;
  auto& PeriodicCell = supercell_.cellLattice();
  if (!(PeriodicCell.explicitly_given)) {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
      R[iat] = current_walker.R[iat] + dt * diffusion_displ[iat] + log_grad[iat];
  } else {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
    {
      ParticlePoint pair_displacements(dt * diffusion_displ[iat] + log_grad[iat]);
      if (PeriodicCell.isOutsideCell(PeriodicCell.toLattice(pair_displacements)))
        return false;
      ParticlePoint proposal_pos(current_walker.R[iat] + pair_displacements);
      if (!PeriodicCell.isInCell(PeriodicCell.toLattice(proposal_pos)))
        return false;
      R[iat] = proposal_pos;
    }
  }
  position_store_->setAllPositions(R);
  for (int i = 0; i < PairwiseTables.size(); i++)
    PairwiseTables[i]->tally_walker_energies(*this);
  if (struct_factor_ptr_)
    struct_factor_ptr_->refreshAllFactors(*this);
  return true;
}

bool ParticleSystem::proposeFullMoveWithDrift(const SampleConfig_t& current_walker,
                                                const ParticleCoordList& log_grad,
                                                const ParticleCoordList& diffusion_displ,
                                                const std::vector<WorkFloatType>& dt)
{
  active_particle_  = -1;
  auto& PeriodicCell = supercell_.cellLattice();
  if (!(PeriodicCell.explicitly_given)) {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
      R[iat] = current_walker.R[iat] + dt[iat] * diffusion_displ[iat] + log_grad[iat];
  } else {
    for (int iat = 0; iat < diffusion_displ.size(); ++iat)
    {
      ParticlePoint pair_displacements(dt[iat] * diffusion_displ[iat] + log_grad[iat]);
      if (PeriodicCell.isOutsideCell(PeriodicCell.toLattice(pair_displacements)))
        return false;
      ParticlePoint proposal_pos(current_walker.R[iat] + pair_displacements);
      if (!PeriodicCell.isInCell(PeriodicCell.toLattice(proposal_pos)))
        return false;
      R[iat] = proposal_pos;
    }
  }
  position_store_->setAllPositions(R);

  for (int i = 0; i < PairwiseTables.size(); i++)
    PairwiseTables[i]->tally_walker_energies(*this);
  if (struct_factor_ptr_)
    struct_factor_ptr_->refreshAllFactors(*this);
  return true;
}

void ParticleSystem::commitMove(IntIndex iat)
{
#ifndef NDEBUG
  if (iat != active_particle_)
    throw std::runtime_error("Bug detected by commitMove! Request electron is not active!");
#endif
  ScopedWallTimer refresh_scope(myTimerSet[Timer_commit]);
  position_store_->setParticlePosAt(active_position_, iat);
  for (int i = 0; i < PairwiseTables.size(); i++)
    PairwiseTables[i]->update(iat);

  R[iat]       = active_position_;
  spin_moves[iat]   = active_spin_value_;
  active_particle_ = -1;
}

void ParticleSystem::commitOrRevertMove(IntIndex iat, bool accept_flags)
{
  if (accept_flags)
    commitMove(iat);
  else
    discardMove(iat);
}

void ParticleSystem::discardMove(IntIndex iat)
{
#ifndef NDEBUG
  if (iat != active_particle_)
    throw std::runtime_error("Bug detected by discardMove! Request electron is not active!");
#endif
  active_particle_ = -1;
}

template<OffsetKind CT>
void ParticleSystem::batch_commitOrRevertMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                       IntIndex iat,
                                       const std::vector<bool>& accepted_flags)
{
  if constexpr (CT == OffsetKind::SPIN_AUGMENTED)
    batch_commitOrRevertSpinMove(particle_sets, iat, accepted_flags);
  batch_commitOrRevertMove(particle_sets, iat, accepted_flags);
}


void ParticleSystem::batch_commitOrRevertMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                       IntIndex iat,
                                       const std::vector<bool>& accepted_flags)
{
  ParticleSystem& p_head = particle_sets.getHead();
  ScopedWallTimer refresh_scope(p_head.myTimerSet[Timer_commit]);

  const auto pos_store_list(gatherCoordsRefs(particle_sets));
  std::vector<ParticlePoint> candidate_positions;
  candidate_positions.reserve(particle_sets.size());
  for (const ParticleSystem& particle_set : particle_sets)
    candidate_positions.push_back(particle_set.active_position_);
  p_head.position_store_->batch_acceptPositions(pos_store_list, iat, candidate_positions, accepted_flags);

  forEachTableCohort(particle_sets, [&](int i, const RefListWithHead<SeparationTable>& sep_tables) {
    p_head.PairwiseTables[i]->batch_refresh(sep_tables, iat, accepted_flags);
  });

  for (int iw = 0; iw < particle_sets.size(); iw++)
  {
    ParticleSystem& walker_set = particle_sets[iw];
    assert(iat == walker_set.active_particle_);
    if (accepted_flags[iw])
      walker_set.R[iat] = walker_set.active_position_;
    assert(walker_set.R[iat] == walker_set.position_store_->getAllPositions()[iat]);
  }
  for (ParticleSystem& walker_set : particle_sets)
    walker_set.active_particle_ = -1;
}

void ParticleSystem::batch_commitOrRevertSpinMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                           IntIndex iat,
                                           const std::vector<bool>& accepted_flags)
{
  for (int iw = 0; iw < particle_sets.size(); iw++)
  {
    assert(iat == particle_sets[iw].active_particle_);
    if (accepted_flags[iw])
      particle_sets[iw].spin_moves[iat] = particle_sets[iw].active_spin_value_;
  }
}

void ParticleSystem::batch_commitOrRevertFullMove(const RefListWithHead<ParticleSystem>& particle_sets,
                                                   const std::vector<bool>& accept_flags)
{
  const size_t walker_population = particle_sets.size();
  assert(walker_population > 0 && "All-particle transaction cohort must not be empty.");
  const ParticleSystem& p_head = particle_sets.getHead();
  const size_t particle_population  = p_head.particleCount();
#ifndef NDEBUG
  validateCohortTopology(particle_sets);
  for (size_t iw = 0; iw < walker_population; ++iw)
  {
    if (particle_sets[iw].active_particle_ != -1)
      throw std::runtime_error("Cannot resolve an all-particle transaction with an active particle.");
    if (particle_sets[iw].spin_moves.size() != particle_population)
      throw std::runtime_error("All-particle transaction particle counts do not match.");
  }
#endif

  ParticleBatchBuffers& batch_buffers = particle_sets.getHead().batch_mem_handle_.fetchResource();
  if (!batch_buffers.full_move_in_progress)
    throw std::runtime_error("Cannot resolve an all-particle transaction before making a proposal.");
  std::vector<bool>& reverted_flags = batch_buffers.reverted_flags;
  reverted_flags.resize(walker_population);
  auto any_walker_rejected = false;
  for (size_t iw = 0; iw < walker_population; ++iw)
  {
    reverted_flags[iw] = !accept_flags[iw];
    if (reverted_flags[iw])
    {
      for (size_t ip = 0; ip < particle_population; ++ip)
      {
        const size_t packed_index = ip * walker_population + iw;
        particle_sets[iw].R[ip]        = batch_buffers.backup_positions[packed_index];
        particle_sets[iw].spin_moves[ip]    = batch_buffers.backup_spins[packed_index];
      }
      particle_sets[iw].position_store_->setAllPositions(particle_sets[iw].R);
      any_walker_rejected = true;
    }
    particle_sets[iw].active_particle_ = -1;
  }

  if (!any_walker_rejected)
  {
    batch_buffers.full_move_in_progress = false;
    return;
  }

  auto& dts = particle_sets.getHead().PairwiseTables;
  for (size_t idt = 0; idt < dts.size(); ++idt)
  {
    const auto sep_tables(gatherDistTableRefs(particle_sets, idt));
    dts[idt]->batch_rebuildState(sep_tables, reverted_flags, particle_sets);
  }

  if (particle_sets.getHead().struct_factor_ptr_)
  {
    auto struct_factor_list = gatherStructFactorRefs(particle_sets);
    FourierDensity::batch_refreshAllFactors(struct_factor_list, particle_sets);
  }
  batch_buffers.full_move_in_progress = false;
}

void ParticleSystem::endSingleMoves(bool skipFourier)
{
  ScopedWallTimer endSingleMoves_scope(myTimerSet[Timer_endSingleMoves]);
  position_store_->endSingleMoves();
  if (!skipFourier && struct_factor_ptr_)
    struct_factor_ptr_->refreshAllFactors(*this);
  active_particle_ = -1;
}

void ParticleSystem::batch_endSingleMoves(const RefListWithHead<ParticleSystem>& particle_sets, bool skipFourier)
{
  ParticleSystem& p_head = particle_sets.getHead();
  ScopedWallTimer endSingleMoves_scope(p_head.myTimerSet[Timer_endSingleMoves]);

  for (ParticleSystem& particle_set : particle_sets)
  {
    particle_set.position_store_->endSingleMoves();
    particle_set.active_particle_ = -1;
  }

  if (!skipFourier && p_head.struct_factor_ptr_)
  {
    auto struct_factor_list = gatherStructFactorRefs(particle_sets);
    FourierDensity::batch_refreshAllFactors(struct_factor_list, particle_sets);
  }
}

void ParticleSystem::proposeVirtualMove(const ParticlePoint& proposal_pos)
{
  active_particle_ = -1;
  active_position_  = proposal_pos;
  for (size_t i = 0; i < PairwiseTables.size(); ++i)
    PairwiseTables[i]->move(*this, proposal_pos, active_particle_, false);
}

void ParticleSystem::restoreWalker(SampleConfig_t& current_walker, bool single_move)
{
  ScopedWallTimer refresh_scope(myTimerSet[Timer_restore]);
  R     = current_walker.R;
  spin_moves = current_walker.spin_moves;
  position_store_->setAllPositions(R);
  G = current_walker.G;
  L = current_walker.L;
  if (single_move)
  {
    for (int i = 0; i < PairwiseTables.size(); i++)
      if (PairwiseTables[i]->getTableFlags() & DistTableMode::FULL_TABLE_ALWAYS)
        PairwiseTables[i]->tally_walker_energies(*this);
  }

  active_particle_ = -1;
}

void ParticleSystem::batch_restoreWalker(const RefListWithHead<ParticleSystem>& particle_sets,
                                const RefList<SampleConfig_t>& walker_list,
                                const std::vector<bool>& rebuild_state,
                                bool single_move)
{
  auto& p_head = particle_sets.getHead();
  ScopedWallTimer restore_scope(p_head.myTimerSet[Timer_restore]);

  auto applyWalkerConfig = [](ParticleSystem& particle_set, SampleConfig_t& current_walker) {
    particle_set.R     = current_walker.R;
    particle_set.spin_moves = current_walker.spin_moves;
    particle_set.position_store_->setAllPositions(particle_set.R);
  };
  for (int iw = 0; iw < particle_sets.size(); ++iw)
    if (rebuild_state[iw])
      applyWalkerConfig(particle_sets[iw], walker_list[iw]);

  if (single_move)
  {
    auto& dts = p_head.PairwiseTables;
    for (int i = 0; i < dts.size(); ++i)
    {
      const auto sep_tables(gatherDistTableRefs(particle_sets, i));
      dts[i]->batch_rebuildState(sep_tables, rebuild_state, particle_sets);
    }
  }
}

void ParticleSystem::storeWalker(SampleConfig_t& current_walker)
{
  current_walker.R     = R;
  current_walker.spin_moves = spin_moves;
  current_walker.G = G;
  current_walker.L = L;
}

void ParticleSystem::batch_storeWalker(const RefListWithHead<ParticleSystem>& walker_particle_sets, const RefList<SampleConfig_t>& walker_list)
{
  for (int iw = 0; iw < walker_particle_sets.size(); ++iw)
    walker_particle_sets[iw].storeWalker(walker_list[iw]);
}


void ParticleSystem::setupPropertyNames()
{
  PropertyTable.clear();
  PropertyTable.add("LogWaveFunc");
  PropertyTable.add("SignPsi");
  PropertyTable.add("UmbrellaWeight");
  PropertyTable.add("SqDispAccepted");
  PropertyTable.add("SqDispProposed");
  PropertyTable.add("DriftScale");
  PropertyTable.add("AltEnergy");
  PropertyTable.add("LocalEnergy");
  PropertyTable.add("LocalPotential");

}

void ParticleSystem::registerResources(WorkspacePool& resource_bundle) const
{
  resource_bundle.registerWorkspace(std::make_unique<ParticleBatchBuffers>());
  position_store_->registerResources(resource_bundle);
}

void ParticleSystem::borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ParticleSystem>& particle_sets)
{
  auto& head_set          = particle_sets.getHead();
  head_set.batch_mem_handle_ = resource_bundle.borrowWorkspace<ParticleBatchBuffers>();
  head_set.position_store_->borrowResource(resource_bundle, gatherCoordsRefs(particle_sets));
}

void ParticleSystem::returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ParticleSystem>& particle_sets)
{
  auto& head_set = particle_sets.getHead();
  resource_bundle.returnWorkspace(head_set.batch_mem_handle_);
  head_set.position_store_->returnResource(resource_bundle, gatherCoordsRefs(particle_sets));
}

RefListWithHead<SeparationTable> ParticleSystem::gatherDistTableRefs(const RefListWithHead<ParticleSystem>& particle_sets, int id)
{
  RefListWithHead<SeparationTable> sep_tables(*particle_sets.getHead().PairwiseTables[id]);
  sep_tables.reserve(particle_sets.size());
  for (ParticleSystem& p : particle_sets)
    sep_tables.push_back(*p.PairwiseTables[id]);
  return sep_tables;
}

RefListWithHead<PositionStore> ParticleSystem::gatherCoordsRefs(
    const RefListWithHead<ParticleSystem>& particle_sets)
{
  RefListWithHead<PositionStore> pos_store_list(*particle_sets.getHead().position_store_);
  pos_store_list.reserve(particle_sets.size());
  for (ParticleSystem& p : particle_sets)
    pos_store_list.push_back(*p.position_store_);
  return pos_store_list;
}

RefListWithHead<FourierDensity> ParticleSystem::gatherStructFactorRefs(const RefListWithHead<ParticleSystem>& particle_sets)
{
  RefListWithHead<FourierDensity> struct_factor_list(*particle_sets.getHead().struct_factor_ptr_);
  struct_factor_list.reserve(particle_sets.size());
  for (ParticleSystem& p : particle_sets)
    struct_factor_list.push_back(*p.struct_factor_ptr_);
  return struct_factor_list;
}

void ParticleSystem::createStructFactor()
{
  if (struct_factor_ptr_)
    throw std::runtime_error("Report bug! struct_factor_ptr_ has already been created. Unexpected call sequence.");

  auto& PeriodicCell = cellLattice();
  auto& lr_box   = getLongRangeBox();
  if (PeriodicCell.explicitly_given)
    toCartesian(R);

  if (PeriodicCell.periodicity_kind != CELL_NONPERIODIC)
  {
    run_log() << "\n  Creating Structure Factor for periodic systems " << lr_box.LR_recip_cutoff << std::endl;
    struct_factor_ptr_ = std::make_unique<FourierDensity>(supercell_.getKVectors());
  }

  int count_before_mass = species_table_.numAttributes();
  int mass_slot    = species_table_.registerAttribute("mass_unit_set");
  if (count_before_mass == mass_slot)
  {
    run_log() << "  ParticleSystem::createStructFactor setting mass of  " << displayName() << " to 1.0" << std::endl;
    for (int ig = 0; ig < species_table_.particleCount(); ++ig)
      species_table_(mass_slot, ig) = 1.0;
  }

  position_store_->setAllPositions(R);
}

template void ParticleSystem::batch_proposeMove<OffsetKind::POS>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                        IntIndex iat,
                                                        const MoveOffsets<OffsetKind::POS>& step_offsets,
                                                        NullableRef<std::vector<bool>> move_valid_flags);
template void ParticleSystem::batch_proposeMove<OffsetKind::SPIN_AUGMENTED>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                             IntIndex iat,
                                                             const MoveOffsets<OffsetKind::SPIN_AUGMENTED>& step_offsets,
                                                             NullableRef<std::vector<bool>> move_valid_flags);
template void ParticleSystem::batch_proposeFullMove<OffsetKind::POS>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                    const MoveOffsets<OffsetKind::POS>& move_offsets,
                                                                    std::vector<bool>& move_valid_flags);
template void ParticleSystem::batch_proposeFullMove<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<ParticleSystem>& particle_sets,
    const MoveOffsets<OffsetKind::SPIN_AUGMENTED>& move_offsets,
    std::vector<bool>& move_valid_flags);
template void ParticleSystem::batch_commitOrRevertMove<OffsetKind::POS>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                 IntIndex iat,
                                                                 const std::vector<bool>& accepted_flags);
template void ParticleSystem::batch_commitOrRevertMove<OffsetKind::SPIN_AUGMENTED>(const RefListWithHead<ParticleSystem>& particle_sets,
                                                                      IntIndex iat,
                                                                      const std::vector<bool>& accepted_flags);
}
