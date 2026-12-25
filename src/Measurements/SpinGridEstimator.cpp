

#include "SpinGridEstimator.h"

#include "hdf5.h"

#include "Transport/UniformAbortError.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <SpeciesRegistry.h>
#include <CPU/math.hpp>

namespace simlib
{
SpinGridEstimator::SpinGridEstimator(SpinGridInput&& input,
                               const PeriodicCell& sim_cell,
                               const SpeciesRegistry& species_info,
                               const DataScope dl)
    : MeasureBase(dl, input.get_name(), std::string{SpinGridInput::type_label}),
      input_settings(std::move(input)),
      species_set_(species_info),
      species_population_(getSpeciesCounts(species_info)),
      system_lattice_(sim_cell),
      instance_settings_(buildInstanceSettings(input_settings, system_lattice_))
{
  storage_scope_ = dl;
  storage_.resize(packedDataCount());
  if (input_settings.get_emit_report())
    print_report("  ");
}

SpinGridEstimator::SpinGridEstimator(const SpinGridEstimator& sdn, DataScope dl) : SpinGridEstimator(sdn)
{
  storage_scope_ = dl;
}

SpinGridEstimator::InstanceSettings SpinGridEstimator::buildInstanceSettings(const SpinGridInput& input,
                                                                          const PeriodicCell& system_lattice)
{
  std::optional<PeriodicCell> region_lattice;
  if (input.hasRegionLattice())
    region_lattice = input.get_region_lattice();

  if (!region_lattice && system_lattice.periodicity_kind == CELL_NONPERIODIC)
    throw UniformAbortError("SpinGridMeasure input: an explicit cell is required for a fully open run cell");

  const PeriodicCell& active_lattice = region_lattice ? *region_lattice : system_lattice;
  SpinGridInput::ResolvedGeometry derived_settings = input.deriveGeometry(active_lattice);
  MCTRAITS::PointVec implicit_corner_frac                        = system_lattice.toLattice(derived_settings.box_origin);
  std::optional<WrappedRegionCell> wrapped_region_cell =
      makeWrappedRegion(input, system_lattice, region_lattice, derived_settings.box_origin);

  return {std::move(region_lattice), std::move(derived_settings), implicit_corner_frac,
          std::move(wrapped_region_cell)};
}

std::optional<SpinGridEstimator::WrappedRegionCell> SpinGridEstimator::makeWrappedRegion(
    const SpinGridInput& input,
    const PeriodicCell& system_lattice,
    const std::optional<PeriodicCell>& region_lattice,
    const MCTRAITS::PointVec& region_origin)
{
  if (!input.hasWrapping())
    return std::nullopt;

  assert(region_lattice);
  if (system_lattice.periodicity_kind != SUPERCELL_PERIODIC)
    throw UniformAbortError("SpinGridMeasure input: folding requires a fully periodic run cell");

  FullTensor<FullReal, MCTRAITS::DIM> integer_transform;
  for (int i = 0; i < MCTRAITS::DIM; ++i)
  {
    const MCTRAITS::PointVec region_frac = region_lattice->toLattice(system_lattice.Rv[i]);
    for (int j = 0; j < MCTRAITS::DIM; ++j)
    {
      const FullReal rounded_index = std::round(region_frac[j]);
      const FullReal tolerance       = wrapping_fit_absolute_tolerance +
          wrapping_fit_relative_tolerance *
              std::max(std::abs(static_cast<FullReal>(region_frac[j])), std::abs(rounded_index));
      if (!simlib::isfinite(region_frac[j]) || std::abs(region_frac[j] - rounded_index) > tolerance)
        throw UniformAbortError(
            "SpinGridMeasure input: folding requires run and measurement cells to be commensurate");
      integer_transform(i, j) = rounded_index;
    }
  }

  const FullReal integer_det = det(integer_transform);
  if (!simlib::isfinite(integer_det) || integer_det == 0.0)
    throw UniformAbortError("SpinGridMeasure input: folding requires a nonsingular cell transformation");

  PeriodicCell reduced_region_lattice;
  for (int i = 0; i < MCTRAITS::DIM; ++i)
  {
    const MCTRAITS::PointVec axis_frac = system_lattice.toLattice(region_lattice->Rv[i]);
    for (int j = 0; j < MCTRAITS::DIM; ++j)
      reduced_region_lattice.R(i, j) = axis_frac[j];
  }
  reduced_region_lattice.reset();
  return WrappedRegionCell{system_lattice.toLattice(region_origin), std::move(reduced_region_lattice)};
}

void SpinGridEstimator::addWeightToGrid(size_t point, MCTRAITS::WorkFloatType walker_weight)
{
  if (storage_scope_ == DataScope::cohort)
  {
    storage_[point] += walker_weight;
  }
  else if (!(storage_scope_ == DataScope::queue)) {
    throw std::runtime_error("You cannot accumulate to a SpinGridEstimator with datalocality of this type");
  } else {
    storage_.push_back(point);
    storage_.push_back(walker_weight);
  }
}

void SpinGridEstimator::accumulate(const RefList<LatticeWalker>& walker_list,
                                const RefList<ParticleSystem>& walker_particle_sets,
                                const RefList<TrialWF>& trial_wf_refs,
                                const RefList<MCHamiltonian>& hamiltonian_refs,
                                RngInterface<FullReal>& rng)
{
  const auto& dp_ = instance_settings_.derived_settings.indexing;
  std::optional<RegionBounds> region_bounds;
  if (input_settings.hasRegionLattice() && !input_settings.hasWrapping() && system_lattice_.periodicity_kind != CELL_NONPERIODIC)
    region_bounds = getRegionBounds();

  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    LatticeWalker& walker     = walker_list[iw];
    ParticleSystem& particle_set     = walker_particle_sets[iw];
    MCTRAITS::WorkFloatType walker_weight = walker.BranchWeight;
    assert(walker_weight >= 0);
    accumulated_weight_ += walker_weight;
    int p         = 0;
    size_t offset = 0;
    for (int s = 0; s < species_set_.size(); ++s, offset += dp_.total_points)
      for (int ps = 0; ps < species_population_[s]; ++ps, ++p)
      {
        size_t point = offset;
        if (!input_settings.hasRegionLattice())
        {
          const MCTRAITS::PointVec u = system_lattice_.toLattice(particle_set.R[p]) - instance_settings_.implicit_corner_frac;
          for (int d = 0; d < MCTRAITS::DIM; ++d)
            point += dp_.index_multipliers[d] * static_cast<int>(dp_.bin_counts[d] * (u[d] - std::floor(u[d])));
          addWeightToGrid(point, walker_weight);
        }
        else if (input_settings.hasWrapping())
        {
          if (getWrappedRegionPoint(particle_set.R[p], point))
            addWeightToGrid(point, walker_weight);
        }
        else if (system_lattice_.periodicity_kind == CELL_NONPERIODIC)
        {
          if (getRegionPointOpen(particle_set.R[p], point))
            addWeightToGrid(point, walker_weight);
        }
        else if (getRegionPointPeriodic(particle_set.R[p], *region_bounds, point))
          addWeightToGrid(point, walker_weight);
      }
  }
}

std::vector<int> SpinGridEstimator::getSpeciesCounts(const SpeciesRegistry& species_info)
{
  std::vector<int> species_counts;
  int index = species_info.lookupAttributeIndex("group_size_attr");
  if (index < 0)
    throw std::runtime_error("SpinGridMeasure(P) Species set does not have the required attribute 'group_size_attr'");
  for (int s = 0; s < species_info.size(); ++s)
    species_counts.push_back(species_info(index, s));
  return species_counts;
}

bool SpinGridEstimator::getRegionPointOpen(const MCTRAITS::PointVec& position, size_t& point) const
{
  const InstanceSettings& value_tags = instance_settings_;
  const MCTRAITS::PointVec u =
      value_tags.region_lattice->toLattice(position - value_tags.derived_settings.box_origin);
  size_t resolved_point = point;
  for (int d = 0; d < MCTRAITS::DIM; ++d)
  {
    if (u[d] < 0.0 || u[d] >= 1.0)
      return false;
    resolved_point += value_tags.derived_settings.indexing.index_multipliers[d] *
        std::min(static_cast<int>(value_tags.derived_settings.indexing.bin_counts[d] * u[d]),
                 value_tags.derived_settings.indexing.bin_counts[d] - 1);
  }
  point = resolved_point;
  return true;
}

bool SpinGridEstimator::getWrappedRegionPoint(const MCTRAITS::PointVec& position, size_t& point) const
{
  assert(instance_settings_.wrapped_region_cell);
  const WrappedRegionCell& wrapped_region_cell = *instance_settings_.wrapped_region_cell;
  const MCTRAITS::PointVec region_frac =
      wrapped_region_cell.lattice_frac.toLattice(system_lattice_.toLattice(position) - wrapped_region_cell.corner_frac);
  size_t resolved_point = point;
  for (int d = 0; d < MCTRAITS::DIM; ++d)
  {
    FullReal wrapped_frac = region_frac[d] - std::floor(region_frac[d]);
    if (wrapped_frac >= 1.0 - wrapping_coordinate_tolerance)
      wrapped_frac = 0.0;

    const int bin = std::clamp(static_cast<int>(instance_settings_.derived_settings.indexing.bin_counts[d] * wrapped_frac), 0,
                               instance_settings_.derived_settings.indexing.bin_counts[d] - 1);
    resolved_point += instance_settings_.derived_settings.indexing.index_multipliers[d] * bin;
  }
  point = resolved_point;
  return true;
}

SpinGridEstimator::RegionBounds SpinGridEstimator::getRegionBounds() const
{
  RegionBounds unit_bounds;
  const InstanceSettings& value_tags = instance_settings_;
  unit_bounds.lo                            = system_lattice_.toLattice(value_tags.derived_settings.box_origin);
  unit_bounds.hi                            = unit_bounds.lo;
  for (int j = 0; j < MCTRAITS::DIM; ++j)
  {
    const MCTRAITS::PointVec axis_frac = system_lattice_.toLattice(value_tags.region_lattice->Rv[j]);
    for (int d = 0; d < MCTRAITS::DIM; ++d)
      if (axis_frac[d] < 0.0)
        unit_bounds.lo[d] += axis_frac[d];
      else
        unit_bounds.hi[d] += axis_frac[d];
  }
  return unit_bounds;
}

bool SpinGridEstimator::getRegionPointPeriodic(const MCTRAITS::PointVec& position,
                                                                        const RegionBounds& unit_bounds,
                                                                        size_t& point) const
{
  static_assert(MCTRAITS::DIM == 3, "SpinGridMeasure supports three-dimensional cells only");
  MCTRAITS::PointVec system_frac = system_lattice_.toLattice(position);

  std::array<int, 3> nlo{};
  std::array<int, 3> nhi{};
  for (int d = 0; d < MCTRAITS::DIM; ++d)
    if (system_lattice_.periodic_dims[d])
    {
      system_frac[d] -= std::floor(system_frac[d]);
      nlo[d] = static_cast<int>(std::ceil(unit_bounds.lo[d] - system_frac[d]));
      nhi[d] = static_cast<int>(std::floor(unit_bounds.hi[d] - system_frac[d]));
    }

  const MCTRAITS::PointVec home_pos = system_lattice_.toEuclidean(system_frac);
  for (int nx = nlo[0]; nx <= nhi[0]; ++nx)
    for (int ny = nlo[1]; ny <= nhi[1]; ++ny)
      for (int nz = nlo[2]; nz <= nhi[2]; ++nz)
      {
        const MCTRAITS::PointVec periodic_copy = home_pos + nx * system_lattice_.Rv[0] + ny * system_lattice_.Rv[1] +
            nz * system_lattice_.Rv[2];
        if (getRegionPointOpen(periodic_copy, point))
          return true;
      }
  return false;
}

void SpinGridEstimator::print_report(const std::string& pad)
{
  const InstanceSettings& value_tags = instance_settings_;
  const auto& dp_                      = value_tags.derived_settings.indexing;
  run_log() << pad << "SpinGridMeasure summary" << std::endl;
  run_log() << pad << "  dim     = " << MCTRAITS::DIM << std::endl;
  run_log() << pad << "  total_points = " << dp_.total_points << std::endl;
  const PeriodicCell& active_lattice =
      value_tags.region_lattice ? *value_tags.region_lattice : system_lattice_;
  const MCTRAITS::PointVec region_corner =
      value_tags.region_lattice ? value_tags.derived_settings.box_origin : system_lattice_.toEuclidean(value_tags.implicit_corner_frac);
  run_log() << pad << "  bin_counts    = " << dp_.bin_counts << std::endl;
  run_log() << pad << "  index_multipliers   = " << dp_.index_multipliers << std::endl;
  run_log() << pad << "  box_origin  = " << region_corner << std::endl;
  run_log() << pad << "  trap_center  = " << region_corner + active_lattice.cell_center << std::endl;
  run_log() << pad << "  unit_cell " << std::endl;
  for (int d = 0; d < MCTRAITS::DIM; ++d)
    run_log() << pad << "    " << d << " " << active_lattice.Rv[d] << std::endl;
  run_log() << pad << "  end cell " << std::endl;
  run_log() << pad << "  num_species_held = " << species_set_.size() << std::endl;
  for (int s = 0; s < species_set_.size(); ++s)
    run_log() << pad << "    species_info[" << s << "]"
              << " = " << species_set_.speciesLabelList[s] << " " << species_population_[s] << std::endl;
  run_log() << pad << "end SpinGridMeasure summary" << std::endl;
}

void SpinGridEstimator::declareOperatorDatasets(h5io_store& file)
{
  std::vector<size_t> owned_indexes;

  std::vector<int> ng(1, instance_settings_.derived_settings.indexing.total_points);

  h5io_group_path h5_group_path{estimator_name_};
  for (int s = 0; s < species_set_.size(); ++s)
  {
    hdf_descriptors_.emplace_back(h5_group_path / species_set_.speciesLabelList[s]);
    auto& oh = hdf_descriptors_.back();
    oh.set_shape(ng, s * instance_settings_.derived_settings.indexing.total_points);
  }
}

size_t SpinGridEstimator::packedDataCount() const
{
  return species_set_.size() * instance_settings_.derived_settings.indexing.total_points;
}

std::unique_ptr<MeasureBase> SpinGridEstimator::cloneForCohort() const
{
  std::size_t data_size    = storage_.size();
  auto replica_locality = storage_scope_;
  if (storage_scope_ == DataScope::rank)
  {
    replica_locality = DataScope::queue;
    int particle_population = std::accumulate(species_population_.begin(), species_population_.end(), 0);
    data_size         = particle_population * 20;
  }
  OwnedPtr<SpinGridEstimator> cloned_instance(std::make_unique<SpinGridEstimator>(*this, replica_locality));
  cloned_instance->tallyData().resize(data_size);
  return cloned_instance;
}

void SpinGridEstimator::beginBlock(int step_count)
{
  if (storage_scope_ == DataScope::queue)
  {
    int particle_population = std::accumulate(species_population_.begin(), species_population_.end(), 0);
    size_t data_size  = particle_population * step_count * 2;
    storage_.reserve(data_size);
    storage_.resize(0);
  }
}

void SpinGridEstimator::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  if (storage_scope_ == DataScope::rank)
  {
    for (MeasureBase& cohort_est : erased_operator_list)
    {
#ifndef NDEBUG
      auto& oeb = dynamic_cast<SpinGridEstimator&>(cohort_est);
#else
      auto& oeb = static_cast<SpinGridEstimator&>(cohort_est);
#endif
      auto& data = oeb.tallyData();
      for (int id = 0; id < data.size(); id += 2)
      {
        size_t point{static_cast<size_t>(data[id])};
        const MCTRAITS::WorkFloatType walker_weight{data[id + 1]};
        storage_[point] += walker_weight;
        accumulated_weight_ += walker_weight;
      }
      oeb.zero();
    }
  }
  else if (storage_scope_ == DataScope::cohort)
  {
    MeasureBase::merge_tallies(erased_operator_list);
  }
  else
  {
    throw std::runtime_error("You cannot call merge on a SpinGridEstimator with this DataScope");
  }
}


}
