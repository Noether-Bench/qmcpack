#include "Measurements/MagnetismGrid.h"
#include "Measurements/Inputs/MagnetismGridInput.h"

namespace simlib
{
MagnetismGrid::MagnetismGrid(MagnetismGridInput&& input_spec, const PeriodicCell& lat)
    : MeasureBase(DataScope::cohort, input_spec.get_name(), std::string{MagnetismGridInput::type_label}),
      input_settings(input_spec),
      sim_cell_(lat)
{
  MagnetismGridInput::ResolvedGeometry computed_params = input_spec.deriveGeometry(lat);

  grid_point_count_ = computed_params.total_points;
  bin_grid_shape_    = computed_params.bin_counts;
  strides_   = computed_params.index_multipliers;

  box_origin_ = computed_params.box_origin;
  box_midpoint_  = box_origin_ + sim_cell_.cell_center;

  sample_total_   = input_settings.get_sample_total();
  quadrature_rule_ = input_settings.integration_method();

  storage_.resize(packedDataCount(), 0);
}

MagnetismGrid::MagnetismGrid(const MagnetismGrid& source_estimator, DataScope dl)
    : MagnetismGrid(source_estimator)
{
  storage_scope_ = dl;
}
void MagnetismGrid::beginBlock(int step_count) {};

void MagnetismGrid::accumulate(const RefList<LatticeWalker>& walker_list,
                                      const RefList<ParticleSystem>& walker_particle_sets,
                                      const RefList<TrialWF>& trial_wf_refs,
                                      const RefList<MCHamiltonian>& hamiltonian_refs,
                                      RngInterface<HighPrecNumber>& rng)
{
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    LatticeWalker& walker      = walker_list[iw];
    ParticleSystem& particle_set      = walker_particle_sets[iw];
    TrialWF& wfn = trial_wf_refs[iw];

    MCTRAITS::WorkFloatType walker_weight = walker.BranchWeight;
    std::vector<NumScalar> spin_x_grid(sample_total_, 0.0);
    std::vector<NumScalar> spin_y_grid(sample_total_, 0.0);
    std::vector<NumScalar> spin_z_grid(sample_total_, 0.0);

    NumScalar sx(0.0);
    NumScalar sy(0.0);
    NumScalar sz(0.0);

    const int np = particle_set.particleCount();
    assert(walker_weight >= 0);

    accumulated_weight_ += walker_weight;
    for (int p = 0; p < np; ++p)
    {
      size_t spin_x_offset = locateBin(particle_set.R[p], 0);
      evaluateSpinIntegrand(particle_set, wfn, p, spin_x_grid, spin_y_grid, spin_z_grid);
      sx = integrateSpinSamples(spin_x_grid);
      sy = integrateSpinSamples(spin_y_grid);
      sz = integrateSpinSamples(spin_z_grid);

      storage_[spin_x_offset] += std::real(sx * walker_weight);
      storage_[spin_x_offset + 1] += std::real(sy * walker_weight);
      storage_[spin_x_offset + 2] += std::real(sz * walker_weight);
    }
  }
}

size_t MagnetismGrid::packedDataCount() const { return grid_point_count_ * DIM; };

void MagnetismGrid::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  if (storage_scope_ == DataScope::cohort)
  {
    MeasureBase::merge_tallies(erased_operator_list);
  }
  else
  {
    throw std::runtime_error("You cannot call merge on MagnetismGrid with this DataScope");
  }
}

size_t MagnetismGrid::locateBin(const MCTRAITS::PointVec& r, const unsigned int axis_coord) const
{
  assert(axis_coord < MCTRAITS::DIM);
  MCTRAITS::PointVec u = sim_cell_.toLattice(r - box_origin_);
  size_t point    = 0;
  for (int d = 0; d < MCTRAITS::DIM; ++d)
    point += strides_[d] * ((int)(bin_grid_shape_[d] * (u[d] - std::floor(u[d]))));

  return DIM * point + axis_coord;
}

std::unique_ptr<MeasureBase> MagnetismGrid::cloneForCohort() const
{
  std::size_t data_size    = storage_.size();
  auto replica_locality = storage_scope_;

  if (storage_scope_ == DataScope::rank)
  {
    replica_locality = DataScope::queue;
    data_size           = 0;
    throw std::runtime_error("There is no memory savings implementation for MagnetismGrid");
  }

  OwnedPtr<MagnetismGrid> cloned_instance(std::make_unique<MagnetismGrid>(*this, replica_locality));
  cloned_instance->tallyData().resize(data_size);
  return cloned_instance;
};

void MagnetismGrid::buildSampleGrid(std::vector<WorkFloat>& sample_grid) const
{
  sample_grid.resize(sample_total_);
  WorkFloat start = 0.0;
  WorkFloat grid_end_value  = 2 * M_PI;

  switch (quadrature_rule_)
  {
  case QuadratureRule::PARABOLIC_QUADRATURE:
    fillUniformSamples(sample_grid, start, grid_end_value);
    break;
  case QuadratureRule::RANDOM_SAMPLING:
    throw std::runtime_error("Monte Carlo sampling not implemented yet");
    break;
  }
}

void MagnetismGrid::declareOperatorDatasets(h5io_store& file)
{
  std::vector<size_t> owned_indexes;

  std::vector<int> ng(1, packedDataCount());

  h5io_group_path h5_group_path{estimator_name_};
  hdf_descriptors_.emplace_back(h5_group_path);
  auto& oh = hdf_descriptors_.back();
  oh.set_shape(ng, 0);
}

void MagnetismGrid::evaluateSpinIntegrand(ParticleSystem& target_particle_set,
                                                 TrialWF& target_wavefunction,
                                                 const int iat,
                                                 std::vector<NumScalar>& spin_x_grid,
                                                 std::vector<NumScalar>& spin_y_grid,
                                                 std::vector<NumScalar>& spin_z_grid)

{
  std::vector<WorkFloat> sample_grid(sample_total_);
  std::vector<WorkFloat> ds(sample_total_, 0.0);
  std::vector<NumScalar> ratio_values(sample_total_, 0);
  buildSampleGrid(sample_grid);
  for (int sample_idx = 0; sample_idx < sample_total_; sample_idx++)
    ds[sample_idx] = sample_grid[sample_idx] - target_particle_set.spin_moves[iat];

  ProbeParticleSet vp(target_particle_set);
  std::vector<SpatialLocation> dV(sample_total_, 0);
  vp.proposeMovesWithSpin(target_particle_set, iat, dV, ds);
  target_wavefunction.computeRatios(vp, ratio_values);

  const std::complex<WorkFloat> eye(0, 1.0);

  for (int sample_idx = 0; sample_idx < sample_total_; sample_idx++)
  {
    spin_x_grid[sample_idx] = std::real(WorkFloat(2.0) * WorkFloat(std::cos(sample_grid[sample_idx] + target_particle_set.spin_moves[iat])) * ratio_values[sample_idx]);
    spin_y_grid[sample_idx] = std::real(WorkFloat(2.0) * WorkFloat(std::sin(sample_grid[sample_idx] + target_particle_set.spin_moves[iat])) * ratio_values[sample_idx]);
    spin_z_grid[sample_idx] = std::real(WorkFloat(-2.0) * eye * std::sin(ds[sample_idx]) * ratio_values[sample_idx]);
  }
}

void MagnetismGrid::fillUniformSamples(std::vector<WorkFloat>& sample_grid, const WorkFloat start, const WorkFloat grid_end_value) const
{
  size_t sample_points = sample_grid.size();
  WorkFloat delta            = (grid_end_value - start) / (sample_points - 1.0);
  for (int i = 0; i < sample_points; i++)
    sample_grid[i] = start + i * delta;
}

MagnetismGrid::NumScalar MagnetismGrid::integrateParabolic(const std::vector<NumScalar>& integrand_grid,
                                                                          WorkFloat grid_spacing) const
{
  NumScalar integral_acc(0.0);
  int quad_sample_count = integrand_grid.size();
  for (int is = 1; is < quad_sample_count - 1; is += 2)
    integral_acc += WorkFloat(4. / 3.) * grid_spacing * integrand_grid[is];

  for (int is = 2; is < quad_sample_count - 1; is += 2)
    integral_acc += WorkFloat(2. / 3.) * grid_spacing * integrand_grid[is];

  integral_acc += WorkFloat(1. / 3.) * grid_spacing * integrand_grid[0];
  integral_acc += WorkFloat(1. / 3.) * grid_spacing * integrand_grid[quad_sample_count - 1];

  return integral_acc;
}

MagnetismGrid::NumScalar MagnetismGrid::integrateSpinSamples(const std::vector<NumScalar>& integrand_grid) const
{
  WorkFloat start  = 0.0;
  WorkFloat grid_end_value   = 2 * M_PI;
  WorkFloat grid_step = (grid_end_value - start) / (sample_total_ - 1.0);
  NumScalar val   = 0.0;
  switch (quadrature_rule_)
  {
  case QuadratureRule::PARABOLIC_QUADRATURE:
    val = integrateParabolic(integrand_grid, grid_step) / WorkFloat(2.0 * M_PI);

    break;
  case QuadratureRule::RANDOM_SAMPLING:
    val = std::accumulate(integrand_grid.begin(), integrand_grid.end(), NumScalar(0));
    val /= WorkFloat(sample_total_);
    break;
  }
  return val;
}

void MagnetismGrid::fillRandomSamples(std::vector<WorkFloat>& sample_grid,
                                              RngInterface<HighPrecNumber>& rng,
                                              WorkFloat start,
                                              WorkFloat grid_end_value) const
{
  size_t total_points = sample_grid.size();
  for (int i = 0; i < total_points; i++)
    sample_grid[i] = (grid_end_value - start) * rng();
}

}
