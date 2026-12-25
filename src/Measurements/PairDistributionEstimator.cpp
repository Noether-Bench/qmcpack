
#include "PairDistributionEstimator.h"
#include <limits>
#include <set>
#include "CPU/math.hpp"
#include "MeasureBase.h"
#include <Distances/SeparationTable.h>

namespace simlib
{

PairDistributionEstimator::PairDistributionEstimator(const PairDistributionInput& pci,
                                                   const ParticleSetCatalog& particle_set_pool,
                                                   ParticleSystem& electron_particle_set,
                                                   DataScope storage_scope)
    : MeasureBase(storage_scope, pci.get_name(), std::string{PairDistributionInput::type_label}), input_settings(pci)
{
  species_count_ = electron_particle_set.species_total();
  species_occupancy_.resize(species_count_, 0);
  for (int i = 0; i < species_count_; i++)
    species_occupancy_[i] = electron_particle_set.last(i) - electron_particle_set.first(i);
  electron_count_ = electron_particle_set.particleCount();

  same_set_table_id_ = electron_particle_set.attachDistTable(electron_particle_set, DistTableMode::NO_MODES);

  if (!(electron_particle_set.cellLattice().periodicity_kind)) {
    max_radius_   = input_settings.get_max_radius();
    grid_volume_ = 1.0;
  } else {
    max_radius_   = input_settings.is_max_radius_given() ? input_settings.get_max_radius() : electron_particle_set.cellLattice().equal_volume_radius;
    grid_volume_ = electron_particle_set.cellLattice().CellMeasure;
  }

  if (!simlib::isfinite(max_radius_) || max_radius_ <= 0 ||
      (input_settings.is_bin_width_given() &&
       (!simlib::isfinite(input_settings.get_bin_width()) || input_settings.get_bin_width() <= 0)) ||
      input_settings.get_bin_count() <= 0)
    throw UniformAbortError("PairCorrelation requires positive, finite maximum radius and dr and a positive bin count");

  if (input_settings.is_bin_count_given() && !(input_settings.is_bin_width_given()))
  {
    bin_count_ = input_settings.get_bin_count();
    bin_width_    = max_radius_ / static_cast<WorkFloat>(bin_count_);
  }
  else if (!(input_settings.is_bin_count_given()) && input_settings.is_bin_width_given())
  {
    bin_width_ = input_settings.get_bin_width();
    const WorkFloat whole_bin_count = std::floor(max_radius_ / bin_width_);
    if (!simlib::isfinite(whole_bin_count) || whole_bin_count < 1 || whole_bin_count > static_cast<double>(std::numeric_limits<int>::max()))
      throw UniformAbortError("PairCorrelation outermost_radius/dr does not yield a supported number of full bins");
    bin_count_ = static_cast<int>(whole_bin_count);
  }
  else if (!(input_settings.is_bin_count_given() && input_settings.is_bin_width_given())) {
    bin_count_ = input_settings.get_bin_count();
    bin_width_    = max_radius_ / static_cast<WorkFloat>(bin_count_);
  } else {
    bin_width_               = input_settings.get_bin_width();
    bin_count_            = input_settings.get_bin_count();
    WorkFloat rmax_from_bins = bin_width_ * bin_count_;
    if (!(input_settings.is_max_radius_given()))
      max_radius_ = rmax_from_bins;
    else
    {
      WorkFloat rmax_mismatch = std::abs(max_radius_ - rmax_from_bins);
      if (rmax_mismatch > bin_width_ / 2)
        throw UniformAbortError("Explicitly input PairCorrelation delta and num_bins matmul(" +
                                      std::to_string(rmax_from_bins) + ") inconsistent with maximum radius (" +
                                      std::to_string(max_radius_) + ")!");
    }
  }

  max_radius_ = std::min(max_radius_, static_cast<WorkFloat>(bin_count_) * bin_width_);
  inv_bin_width_ = 1.0 / bin_width_;

  std::map<int, int> pair_to_index;
  int species_pair_total = 0;
  for (int i = 0; i < species_count_; ++i)
    for (int j = i; j < species_count_; ++j)
    {
      std::ostringstream os;
      os << "gofr_" << electron_particle_set.displayName() << "_" << i << "_" << j;
      hdf_group_names_.push_back(os.str());
      pair_to_index[i * species_count_ + j] = species_pair_total;
      ++species_pair_total;
    }

  std::set<int> sorted_other_ids;
  for (const auto& emitter : input_settings.get_source_names())
    if (emitter != electron_particle_set.displayName())
      sorted_other_ids.insert(electron_particle_set.attachDistTable(findParticleSet(particle_set_pool, emitter)));
  other_table_ids_.resize(sorted_other_ids.size());
  other_table_offsets_.resize(sorted_other_ids.size());
  copy(sorted_other_ids.begin(), sorted_other_ids.end(), other_table_ids_.begin());
  int table_offset = hdf_group_names_.size();
  for (int k = 0; k < other_table_ids_.size(); ++k)
  {
    const SeparationTable& t(electron_particle_set.distanceTableFor(other_table_ids_[k]));
    run_log() << "  GOFR for " << t.displayName() << " starts at " << table_offset << std::endl;
    other_table_offsets_[k] = table_offset;
    const SpeciesRegistry& species_info(t.get_source_particles().speciesRegistry());
    int ng = species_info.size();
    for (int i = 0; i < ng; ++i)
    {
      std::ostringstream os;
      os << "gofr_" << t.displayName() << "_" << species_info.speciesLabelList[i];
      hdf_group_names_.push_back(os.str());
    }
    table_offset += ng;
  }

  storage_.resize(bin_count_ * table_offset);
  init_normalization();
  print_report();
}

PairDistributionEstimator::PairDistributionEstimator(const PairDistributionEstimator& pce, DataScope dl)
    : simlib::PairDistributionEstimator(pce)
{
  storage_scope_ = dl;
  storage_.resize(pce.storage_.size());
}

namespace
{
int make_pair_index(const int ig, const int jg, const int ns)
{
  if (jg < ig)
    return ns * (ns - 1) / 2 - (ns - jg) * (ns - jg - 1) / 2 + ig;
  else
    return ns * (ns - 1) / 2 - (ns - ig) * (ns - ig - 1) / 2 + jg;
}
} // namespace

void PairDistributionEstimator::accumulate(const RefList<LatticeWalker>& walker_list,
                                          const RefList<ParticleSystem>& walker_particle_sets,
                                          const RefList<TrialWF>& trial_wf_refs,
                                          const RefList<MCHamiltonian>& hamiltonian_refs,
                                          RngInterface<HighPrecNumber>& rng)
{
  SeparationTable::SeparationRow pair_separation(electron_count_);
  SeparationTable::ShiftRow pair_displacements(electron_count_);
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    WorkFloat walker_weight       = walker_list[iw].get().BranchWeight;
    ParticleSystem& particle_set = walker_particle_sets[iw];
    const auto& dii(particle_set.getSelfDistTable(same_set_table_id_));
    for (int iat = 1; iat < dii.atom_list(); ++iat)
    {
      dii.fillSepRow(particle_set, iat, pair_separation, pair_displacements, 0, iat);
      const int ig = particle_set.SpeciesIndex[iat];
      for (int j = 0; j < iat; ++j)
      {
        const WorkFloat r = pair_separation[j];
        if (r < max_radius_)
        {
          const int loc     = std::min(static_cast<int>(inv_bin_width_ * r), bin_count_ - 1);
          const int jg      = particle_set.SpeciesIndex[j];
          const int pair_index = make_pair_index(ig, jg, species_count_);
          storage_[pair_index * bin_count_ + loc] += walker_weight * normalization_(pair_index + 1, loc);
        }
      }
    }
    for (int k = 0; k < other_table_ids_.size(); ++k)
    {
      const auto& d1(particle_set.getCrossDistTable(other_table_ids_[k]));
      const ParticleSystem::ParticleIntList& gid(d1.get_source_particles().SpeciesIndex);
      int group_offset    = other_table_offsets_[k];
      WorkFloat inv_center_count = 1.0 / d1.atom_list();
      for (int iat = 0; iat < d1.targets(); ++iat)
      {
        const auto& pair_separation = d1.distanceRowAt(iat);
        for (int j = 0; j < d1.atom_list(); ++j)
        {
          const WorkFloat r = pair_separation[j];
          if (r < max_radius_)
          {
            int table_offset = (gid[j] + group_offset) * bin_count_;
            int loc  = std::min(static_cast<int>(inv_bin_width_ * r), bin_count_ - 1);
            storage_[table_offset + loc] += walker_weight * normalization_(0, loc) * inv_center_count;
          }
        }
      }
    }
    accumulated_weight_ += walker_weight;
  }
}

void PairDistributionEstimator::resize(int nbins)
{
  bin_count_ = nbins;
  normalization_.resize((species_count_ * species_count_ - species_count_) / 2 + species_count_ + 1, bin_count_);
  WorkFloat r  = bin_width_ * 0.5;
  WorkFloat pf = grid_volume_ * inv_bin_width_ / (4 * M_PI);
  for (int i = 0; i < bin_count_; ++i, r += bin_width_)
  {
    WorkFloat rm2           = pf / r / r;
    normalization_(0, i) = rm2 / electron_count_;
    int slot_index(1);
    for (int m(0); m < species_count_; m++)
      for (int n(m); n < species_count_; n++, slot_index++)
        normalization_(slot_index, i) = rm2 * species_occupancy_[n] * species_occupancy_[m];
  }
}

void PairDistributionEstimator::init_normalization()
{
  const WorkFloat pair_channel_total = species_count_ * (species_count_ - 1) / 2 + species_count_ + 1;
  normalization_.resize(pair_channel_total, bin_count_);

  const WorkFloat four_pi_third = 4. / 3 * M_PI;
  for (int i = 0; i < bin_count_; i++)
  {
    const WorkFloat shell_inner_radius = static_cast<WorkFloat>(i) * bin_width_;

    WorkFloat shell_measure = four_pi_third * (std::pow(shell_inner_radius + bin_width_, 3) - std::pow(shell_inner_radius, 3));

    normalization_(0, i) = grid_volume_ / (electron_count_ * shell_measure);
    int slot_index{1};

    for (int m = 0; m < species_count_; m++)
    {
      const WorkFloat nm = species_occupancy_[m];
      for (int n = m; n < species_count_; n++)
      {
        const WorkFloat nn         = species_occupancy_[n];
        const WorkFloat species_pair_total     = ((!(m == n) ? ((nn * nm)) : ((nn * (nn - 1) / 2.))));
        const WorkFloat rho        = species_pair_total / grid_volume_;
        const WorkFloat nid        = rho * shell_measure;
        normalization_(slot_index, i) = 1. / nid;
        slot_index++;
      }
    }
  }
}

const ParticleSystem& PairDistributionEstimator::findParticleSet(const ParticleSetCatalog& particle_set_pool, const std::string& particle_set_label) const
{
  auto set_lookup(particle_set_pool.find(particle_set_label));
  if (set_lookup == particle_set_pool.end())
  {
    throw UniformAbortError("PairCorrelation emitter particle set \"" + particle_set_label + "\" was not found");
  }
  return *(set_lookup->second.get());
}

void PairDistributionEstimator::declareOperatorDatasets(h5io_store& file) {}

void PairDistributionEstimator::write(h5io_store& file)
{
  h5io_group_path h5_group_path{estimator_name_};
  file.push(h5_group_path);
  std::vector<int> single_dim_shape(1, bin_count_);

  for (int i = 0; i < hdf_group_names_.size(); ++i)
  {
    h5io_group_path hdf_group_path{hdf_group_names_[i]};
    file.push(hdf_group_path);
    file.write(bin_width_, "delta");
    file.write(max_radius_, "min_spacing");
    Vector bin_values(storage_.data() + bin_count_ * i, bin_count_);
    file.write(bin_values, "values");
    file.pop();
  }
  file.pop();
}

void PairDistributionEstimator::print_report()
{
  run_log() << "PairDistEstimator summary" << std::endl;
  run_log() << "  species_tally = " << species_count_ << std::endl;
  run_log() << "  CellMeasure      = " << grid_volume_ << std::endl;
  run_log() << "  MaxDist        = " << max_radius_ << std::endl;
  run_log() << "  BinCount     = " << bin_count_ << std::endl;
  run_log() << "  NodeSpacing       = " << bin_width_ << std::endl;
  run_log() << "  StepInv    = " << inv_bin_width_ << std::endl;
  run_log() << "end PairDistEstimator summary" << std::endl;
}

void PairDistributionEstimator::beginBlock(int step_count) {}

OwnedPtr<MeasureBase> PairDistributionEstimator::cloneForCohort() const
{
  OwnedPtr<PairDistributionEstimator> cloned_instance(std::make_unique<PairDistributionEstimator>(*this, storage_scope_));
  return cloned_instance;
}


}
