
#include <CoreContainers/FixedVector.h>
#include "RegionEnergyTally.h"

namespace simlib
{

using WorkFloat = RegionEnergyTallyEstimator::WorkFloat;

struct ChargedPointSet
{
  RegionEnergyTallyEstimator::ParticleCoordList particle_coords;
  std::vector<RegionEnergyTallyEstimator::WorkFloat> per_particle_charge;
};

auto RegionEnergyTallyEstimator::gatherChargedPoints(const ParticleSystem& particle_set)
{
  const SpeciesRegistry& species_info(particle_set.speciesRegistry());
  int charge_attr_slot = species_info.lookupAttributeIndex("charge_unit_set");
  int num_species_held     = species_info.TotalCount;
  int nps          = particle_set.particleCount();
  std::vector<WorkFloat> per_species_charge;
  per_species_charge.resize(num_species_held);
  std::vector<WorkFloat> per_particle_charge;
  per_particle_charge.resize(nps);
  for (int species_idx = 0; species_idx < num_species_held; species_idx++)
    per_species_charge[species_idx] = species_info(charge_attr_slot, species_idx);
  for (int i = 0; i < nps; i++)
    per_particle_charge[i] = per_species_charge[particle_set.SpeciesIndex[i]];
  ParticleCoordList particle_coords;
  particle_coords.resize(particle_set.R.size());
  for (int i = 0; i < particle_set.R.size(); i++)
    particle_coords[i] = particle_set.R[i];
  if (particle_set.cellLattice().periodicity_kind != CELL_NONPERIODIC)
    particle_set.minImageWrap(particle_coords);
  return ChargedPointSet{particle_coords, per_particle_charge};
}

RegionEnergyTallyEstimator::RegionEnergyTallyEstimator(const RegionEnergyTallyInput& input,
                                                   const ParticleSetCatalog& particle_set_pool,
                                                   DataScope storage_scope)
    : MeasureBase(storage_scope, input.get_name(), std::string{RegionEnergyTallyInput::type_label}),
      input_settings(input),
      dynamic_particle_set_(findParticleSet(particle_set_pool, input.dynamicSetName()))
{
  needs_listener_ = true;
  estimator_name_           = input.get_name();
  particle_total_       = dynamic_particle_set_.particleCount();
  if (!(input_settings.staticSetName().empty()))
  {
    static_particle_set_.emplace(findParticleSet(particle_set_pool, input.staticSetName()));
    ion_count_ = static_particle_set_->particleCount();
    if (!input.tallyAtIons())
      particle_total_ += ion_count_;
  }

  buildAnchorPoints(dynamic_particle_set_, static_particle_set_);

  bool pbc_active = dynamic_particle_set_.cellLattice().periodicity_kind != CELL_NONPERIODIC;

  grid_configs_ = input.spaceGridConfigs();
  region_grids_.reserve(grid_configs_.size());
  for (int ig = 0; ig < grid_configs_.size(); ++ig)
  {
    region_grids_.emplace_back(
        std::make_unique<BinnedValueGrid<WorkFloat>>(grid_configs_[ig], anchors_->anchorPoints(), N_TALLY_SLOTS, pbc_active));
  }
}

RegionEnergyTallyEstimator::RegionEnergyTallyEstimator(const RegionEnergyTallyEstimator& ede, const DataScope dl)
    : MeasureBase(dl, ede.input_settings.get_name(), std::string{RegionEnergyTallyInput::type_label}),
      input_settings(ede.input_settings),
      dynamic_particle_set_(ede.dynamic_particle_set_),
      static_particle_set_(ede.static_particle_set_),
      particle_total_(ede.particle_total_),
      ion_count_(ede.ion_count_),
      grid_configs_(ede.grid_configs_)
{
  needs_listener_ = true;
  storage_scope_     = dl;

  buildAnchorPoints(dynamic_particle_set_, static_particle_set_);

  for (const auto& source_grid : ede.region_grids_)
    region_grids_.emplace_back(std::make_unique<BinnedValueGrid<WorkFloat>>(*source_grid));
}

void RegionEnergyTallyEstimator::buildAnchorPoints(ParticleSystem& dynamic_particle_set,
                                                          const std::optional<ParticleSystem>& static_particle_set)
{

  RefList<ParticleSystem> anchor_sets;

  if (static_particle_set_)
  {
    dist_table_slot_ = dynamic_particle_set_.attachDistTable(static_particle_set_.value());
    anchor_sets.emplace_back(static_particle_set_.value());
  }

  scratch_coords_.resize(particle_total_);
  tally_matrix_.resize(particle_total_, N_TALLY_SLOTS);

  storage_.resize(N_TALLY_SLOTS + ((!(input_settings.tallyAtIons()) ? (0) : (ion_count_ * N_TALLY_SLOTS))));
  outside_flags_.resize(particle_total_, true);
  anchors_ = std::make_unique<AnchorPoints>(input_settings.anchorInput(), dynamic_particle_set_, anchor_sets);
}

RegionEnergyTallyEstimator::~RegionEnergyTallyEstimator() {};

ValueHookVector<MCTraits::WorkFloatType>::ReportCallback RegionEnergyTallyEstimator::makeValueRecorder(
    CohortEnergyValues<WorkFloat>& perNameValues)
{
  return [&perNameValues](const int walker_slot, const std::string& name, const Vector<WorkFloat>& sampleValues) {
    if (perNameValues.find(name) == perNameValues.end())
      perNameValues[name] = {};
    if (walker_slot >= perNameValues[name].size())
      perNameValues[name].resize(walker_slot + 1);
    perNameValues[name][walker_slot] = sampleValues;
  };
}

void RegionEnergyTallyEstimator::attachListeners(MCHamiltonian& ham_head)
{
  ValueHookVector<WorkFloat> kineticTap("kinetic", makeValueRecorder(kinetic_cache_));
  MCHamiltonian::batch_registerKineticProbe(ham_head, kineticTap);
  ValueHookVector<WorkFloat> localPotentialTap("potential", makeValueRecorder(local_pot_cache_));
  MCHamiltonian::batch_registerLocalPotentialProbe(ham_head, localPotentialTap);
  if (static_particle_set_)
  {
    ValueHookVector<WorkFloat> ionPotentialTap("potential", makeValueRecorder(local_ion_pot_cache_));
    MCHamiltonian::batch_registerLocalIonPotentialProbe(ham_head, ionPotentialTap);
  }
}

const ParticleSystem& RegionEnergyTallyEstimator::findParticleSet(const ParticleSetCatalog& set_pool, const std::string& particle_set_label) const
{
  auto set_lookup(set_pool.find(particle_set_label));
  if (set_lookup == set_pool.end())
    throw UniformAbortError("SpatialSets set pool does not contain \"" + particle_set_label +
                                  "\" so RegionEnergyTallyEstimator::get_particleset fails!");
  return *(set_lookup->second.get());
}

void RegionEnergyTallyEstimator::tally_walker_energies(ParticleSystem& particle_set, const LatticeWalker& walker, const int walker_slot)
{
  int pack_index = 0;
  {
    const ParticleCoordList& target_coords = particle_set.R;
    for (int i = 0; i < target_coords.size(); i++)
    {
      scratch_coords_[pack_index] = target_coords[i];
      ++pack_index;
    }
  }
  if (static_particle_set_ && !input_settings.tallyAtIons())
  {
    const ParticleCoordList& static_coords = static_particle_set_->R;
    for (int i = 0; i < static_coords.size(); i++)
    {
      scratch_coords_[pack_index] = static_coords[i];
      ++pack_index;
    }
  }

  if (particle_set.cellLattice().periodicity_kind != CELL_NONPERIODIC)
    particle_set.minImageWrap(scratch_coords_);
  WorkFloat walker_weight = walker.BranchWeight;
  pack_index     = 0;
  {
    const auto& Ts = combined_kinetic_[walker_slot];
    const auto& Vd = combined_local_pot_[walker_slot];
    const int target_count = particle_set.particleCount();
    for (int i = 0; i < target_count; i++)
    {
      tally_matrix_(pack_index, W) = walker_weight;
      tally_matrix_(pack_index, T) = walker_weight * Ts[i];
      tally_matrix_(pack_index, V) = walker_weight * Vd[i];
      ++pack_index;
    }
  }
  if (static_particle_set_)
  {
    const auto& Vs = combined_local_ion_pot_[walker_slot];
    if (!(!input_settings.tallyAtIons())) {
      const auto ion_value_count = Vs.size();
      if (ion_value_count != 0 && ion_value_count != static_cast<std::size_t>(ion_count_))
        throw UniformAbortError("EnergyField estimator \"" + estimator_name_ + "\" received " +
                                      std::to_string(ion_value_count) + " ion potential values for " +
                                      std::to_string(ion_count_) + " static ions.");

      int offset = outside_block_offset + N_TALLY_SLOTS;
      for (int ion = 0; ion < ion_count_; ++ion, offset += N_TALLY_SLOTS)
      {
        storage_[offset + W] += walker_weight;
        if (ion_value_count != 0)
          storage_[offset + V] += walker_weight * Vs[ion];
      }
    } else {
      for (auto ionPotential : Vs)
      {
        tally_matrix_(pack_index, W) = walker_weight;
        tally_matrix_(pack_index, T) = 0.0;
        tally_matrix_(pack_index, V) = walker_weight * ionPotential;
        ++pack_index;
      }
    }
  }
  fill(outside_flags_.begin(), outside_flags_.end(), true);
  for (int i = 0; i < region_grids_.size(); i++)
  {
    BinnedValueGrid<WorkFloat>& sg = *(region_grids_[i]);
    sg.accumulate(scratch_coords_, tally_matrix_, outside_flags_);
  }

  int bi, v;
  const int outside_buffer_end = outside_block_offset + N_TALLY_SLOTS;
  const int flag_count         = outside_flags_.size();
  for (int p = 0; p < flag_count; p++)
  {
    if (outside_flags_[p])
    {
      for (bi = outside_block_offset, v = 0; bi < outside_buffer_end; bi++, v++)
      {
        storage_[bi] += tally_matrix_(p, v);
      }
    }
  }
  ++sample_total_;
}

void RegionEnergyTallyEstimator::declareOperatorDatasets(h5io_store& file)
{
  h5io_group_path h5_group_path{estimator_name_};

  h5io_group_path subgroup_path = h5_group_path / std::string_view("variables");
  file.push(subgroup_path, true);
  file.write(particle_total_, "num_sample_particles");
  auto grid_count = input_settings.spaceGridConfigs().size();
  file.write(grid_count, "grid_count");
  file.write(sample_total_, "usable_samples");

  if (input_settings.tallyAtIons())
  {
    file.write(ion_count_, "source_ion_count");
    if (ion_count_ > 0)
    {
      const std::vector<ParticleSystem::PointVec> ion_coord_list(static_particle_set_->R.begin(), static_particle_set_->R.end());
      file.write(ion_coord_list, "ion_coord_list");
      ion_writer_.set_shape({ion_count_, N_TALLY_SLOTS}, 0);
    }
  }
  file.pop();

  file.push(h5_group_path);

  anchors_->write(file);

  hdf_descriptors_.emplace_back(h5_group_path / "outside");
  auto& outsideDesc = hdf_descriptors_.back();
  std::vector<int> ng(1);
  ng[0] = N_TALLY_SLOTS;
  outsideDesc.set_shape(ng, outside_block_offset);
  for (int i = 0; i < region_grids_.size(); i++)
    region_grids_[i]->declareGridDatasets(file, i);

  file.pop();
}

void RegionEnergyTallyEstimator::write(h5io_store& file)
{
  h5io_group_path h5_group_path{estimator_name_};
  file.push(h5_group_path);
  file.write(outside_flags_, "outside");
  if (input_settings.tallyAtIons() && ion_count_ > 0)
  {
    const std::vector<MCTRAITS::FullReal> ionValueBuffer(storage_.begin() + outside_block_offset + N_TALLY_SLOTS, storage_.end());
    ion_writer_.write(ionValueBuffer.data(), file);
  }
  for (int i = 0; i < region_grids_.size(); i++)
    region_grids_[i]->write(file);
  file.pop();
}

void RegionEnergyTallyEstimator::accumulate(const RefList<LatticeWalker>& walker_list,
                                          const RefList<ParticleSystem>& walker_particle_sets,
                                          const RefList<TrialWF>& trial_wf_refs,
                                          const RefList<MCHamiltonian>& hamiltonian_refs,
                                          RngInterface<HighPrecNumber>& rng)
{
  combined_kinetic_.resize(walker_list.size());
  combined_local_pot_.resize(walker_list.size());
  combined_local_ion_pot_.resize(walker_list.size());

  if (!local_pot_cache_.empty())
    reducePerParticleValues(local_pot_cache_, combined_local_pot_);
  if (!kinetic_cache_.empty())
    reducePerParticleValues(kinetic_cache_, combined_kinetic_);
  if (static_particle_set_)
  {
    if (!local_ion_pot_cache_.empty())
      reducePerParticleValues(local_ion_pot_cache_, combined_local_ion_pot_);
  }
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    accumulated_weight_ += walker_list[iw].get().BranchWeight;
    tally_walker_energies(walker_particle_sets[iw], walker_list[iw], iw);
  }
  auto clear_combined_values = [](auto& combined_values) {
    for (auto& vals_of_walker : combined_values)
      std::fill(vals_of_walker.begin(), vals_of_walker.end(), 0.0);
  };
  clear_combined_values(combined_kinetic_);
  clear_combined_values(combined_local_pot_);
  clear_combined_values(combined_local_ion_pot_);
}

std::size_t RegionEnergyTallyEstimator::packedDataCount() const
{
  std::size_t size = MeasureBase::tallyData().size();
  for (const OwnedPtr<BinnedValueGrid<WorkFloat>>& bin_counts : region_grids_)
    size += bin_counts->valueStorage().size();
  size += 1;
  return size;
}

void RegionEnergyTallyEstimator::serializeToBuffer(PackedBuffer<WorkFloat>& buffer) const
{
  MeasureBase::serializeToBuffer(buffer);
  for (auto& bin_counts : region_grids_)
    buffer.add(bin_counts->valueStorage().begin(), bin_counts->valueStorage().end());
  buffer.add(sample_total_);
}

void RegionEnergyTallyEstimator::deserializeFromBuffer(PackedBuffer<WorkFloat>& buffer)
{
  MeasureBase::deserializeFromBuffer(buffer);
  for (auto& bin_counts : region_grids_)
    buffer.get(bin_counts->valueStorage().begin(), bin_counts->valueStorage().end());
  buffer.get(sample_total_);
}

void RegionEnergyTallyEstimator::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  int num_cohorts = erased_operator_list.size();
  for (int ig = 0; ig < region_grids_.size(); ++ig)
  {
    RefList<BinnedValueGrid<WorkFloat>> cohort_grids;
    cohort_grids.reserve(num_cohorts);
    for (MeasureBase& cohort_est : erased_operator_list)
    {
      RegionEnergyTallyEstimator& cohort_tally = dynamic_cast<RegionEnergyTallyEstimator&>(cohort_est);
      BinnedValueGrid<WorkFloat>& peerGrid         = *(cohort_tally.region_grids_[ig]);
      cohort_grids.push_back(peerGrid);
    }
    BinnedValueGrid<WorkFloat>::merge_tallies(*(region_grids_[ig]), cohort_grids);
  }
  MeasureBase::merge_tallies(erased_operator_list);
}

void RegionEnergyTallyEstimator::zero()
{
  for (auto& spatialbinner : region_grids_)
    spatialbinner->zero();
  MeasureBase::zero();
  sample_total_ = 0;
}

std::unique_ptr<MeasureBase> RegionEnergyTallyEstimator::cloneForCohort() const
{
  auto replica_locality = storage_scope_;
  auto data_size           = this->storage_.size();
  OwnedPtr<RegionEnergyTallyEstimator> cloned_instance(std::make_unique<RegionEnergyTallyEstimator>(*this, replica_locality));
  cloned_instance->tallyData().resize(data_size);
  return cloned_instance;
}

RefList<BinnedValueGrid<RegionEnergyTallyEstimator::WorkFloat>> RegionEnergyTallyEstimator::spaceGridRefs()
{
  return ownedAsRefList(region_grids_);
}

void RegionEnergyTallyEstimator::scaleByWeight(MCTRAITS::WorkFloatType invTotalWeight)
{
  MeasureBase::scaleByWeight(invTotalWeight);
  for (auto& spatialbinner : region_grids_)
    spatialbinner->scaleByWeight(invTotalWeight);
}

void RegionEnergyTallyEstimator::beginBlock(int step_count) {}


}
