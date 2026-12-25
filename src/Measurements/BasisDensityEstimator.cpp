
#include "BasisDensityEstimator.h"
#include <array>
#include "CoreData/AttributeCollection.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MathKernels/DenseMatOps.h"
#include "MiscTools/IterHelpers.h"
#include "MiscTools/text_helpers.h"
#include "type_traits/complex_support.hpp"
#include "Threading/OmpSupport.h"
#include "CPU/math.hpp"

namespace simlib
{
using DenseMatOps::scale_columns;
using DenseMatOps::matmul;
using DenseMatOps::matmul_transB;

auto BasisDensityEstimator::cloneOrbitalSets(const OrbitalByName& orbital_map,
                                             const std::vector<std::string>& orbital_names) -> OrbitalSetClones
{
  OrbitalSetClones orbitalsets;
  orbitalsets.reserve(orbital_names.size());
  for (const auto& name : orbital_names)
  {
    auto orbital_iter = orbital_map.find(name);
    if (orbital_iter == orbital_map.end())
      throw UniformAbortError("BasisDensityEstimator::BasisDensityEstimator orbitalset " + name +
                                    " does not exist.");
    orbitalsets.emplace_back(orbital_iter->second->makeReplica());
  }
  return orbitalsets;
}

BasisDensityEstimator::BasisDensityEstimator(SpatialDensityGridInput&& estimator_input,
                                               const PeriodicCell& sim_cell,
                                               const SpeciesRegistry& species_info,
                                               const OrbitalByName& orbital_map,
                                               const ParticleSystem& target_particle_set)
    : MeasureBase(DataScope::cohort, estimator_input.get_name(), std::string{SpatialDensityGridInput::type_label}),
      input_settings(estimator_input),
      sim_cell_(std::move(sim_cell)),
      species_set_(species_info),
      basis_orbital_set_("BasisDensityEstimator::cubic_weights", cloneOrbitalSets(orbital_map, input_settings.get_basis_orbital_names())),
      spinor_mode_(target_particle_set.usesSpinor()),
      stage_timers_("OneBodyDensityMatrix")
{
  sim_cell_.reset();

  if (input_settings.get_origin_given())
  {
    box_origin_ = input_settings.get_anchor();
    box_midpoint_  = box_origin_ + input_settings.get_grid_scale() * sim_cell_.cell_center;
  }
  else
  {
    if (input_settings.get_midpoint_given())
      box_midpoint_ = input_settings.get_midpoint();
    else
      box_midpoint_ = sim_cell_.cell_center;
    box_origin_ = box_midpoint_ - input_settings.get_grid_scale() * sim_cell_.cell_center;
  }

  grid_volume_   = sim_cell_.CellMeasure * std::exp(CORE_DIM * std::log(input_settings.get_grid_scale()));
  pbc_enabled_ = sim_cell_.periodicity_kind != CELL_NONPERIODIC;

  switch (input_settings.integration_method())
  {
  case QuadratureRule::REGULAR_GRID:
    draw_mode_    = DrawMode::FIXED_WEIGHT;
    draw_count_     = pow(input_settings.anchorPoints(), CORE_DIM);
    sample_weight_factor_      = grid_volume_ / draw_count_;
    grid_strides_[0] = pow(input_settings.anchorPoints(), CORE_DIM - 1);
    for (int d = 1; d < CORE_DIM; ++d)
      grid_strides_[d] = grid_strides_[d - 1] / input_settings.anchorPoints();
    break;
  case QuadratureRule::RANDOM_VOLUME:
    draw_mode_ = DrawMode::FIXED_WEIGHT;
    draw_count_  = input_settings.get_draw_count();
    sample_weight_factor_   = grid_volume_ / draw_count_;
    break;
  case QuadratureRule::DENSITY_SAMPLED:
    draw_mode_ = DrawMode::MARKOV_CHAIN;
    draw_count_  = input_settings.get_draw_count();
    sample_weight_factor_   = 1.0 / draw_count_;
    break;
  }
  sample_positions_.resize(draw_count_);
  if (spinor_mode_)
    spin_samples_.resize(draw_count_);

  if (spinor_mode_ && draw_mode_ != DrawMode::MARKOV_CHAIN)
    throw UniformAbortError("BasisDensityEstimator::BasisDensityEstimator only density sampling implemented "
                                  "for calculations using spinors");

  basis_count_ = basis_orbital_set_.size();
  if (basis_count_ < 1)
    throw UniformAbortError("BasisDensityEstimator::BasisDensityEstimator n_basis_funcs must be greater than one");

  int num_species_held = species_info.size();
  if (!species_set_.containsAttribute("group_size_attr"))
    throw UniformAbortError("BasisDensityEstimator::BasisDensityEstimator error: Species set does not have the "
                                  "required attribute 'group_size_attr'");
  int member_size_attr = species_info.lookupAttribute("group_size_attr");
  int num_sample_particles = 0;
  for (int s = 0; s < num_species_held; ++s)
    num_sample_particles += species_info(member_size_attr, s);
  for (int s = 0; s < num_species_held; ++s)
    species_particle_counts_.push_back(species_info(member_size_attr, s));
  for (int s = 0; s < num_species_held; ++s)
    species_labels_.push_back(species_info.speciesLabelList[s]);

  basis_evals_.resize(basis_count_);
  basis_scale_factors_.resize(basis_count_);

  WorkFloat base_norm = 1.0;
  if (input_settings.get_norm_by_volume())
    base_norm = 1.0 / std::sqrt(grid_volume_);
  for (int i = 0; i < basis_count_; ++i)
    basis_scale_factors_[i] = base_norm;

  per_sample_weights_.resize(draw_count_);
  particle_ratios_.resize(num_sample_particles);

  if (input_settings.get_eval_mode() == EvalStrategy::BASIS_PRODUCT)
  {
    sample_basis_.resize(draw_count_, basis_count_);
    particle_basis_.reserve(num_species_held);
    particle_sample_ratios_.reserve(num_species_held);
    weighted_particle_basis_.reserve(num_species_held);
    BASIS_DENS_.reserve(num_species_held);
    for (int s = 0; s < num_species_held; ++s)
    {
      int species_particles = species_particle_counts_[s];
      particle_basis_.emplace_back(species_particles, basis_count_);
      particle_sample_ratios_.emplace_back(species_particles, draw_count_);
      weighted_particle_basis_.emplace_back(species_particles, basis_count_);
      BASIS_DENS_.emplace_back(basis_count_, basis_count_);
    }
  }

  if (draw_mode_ == DrawMode::MARKOV_CHAIN)
  {
    basis_grad_vecs_.resize(basis_count_);
    basis_second_derivs_.resize(basis_count_);
    if (spinor_mode_)
      basis_spin_derivs_.resize(basis_count_);
  }

  if (!input_settings.get_basis_is_normed())
  {
    ParticleSystem pset_scratch(target_particle_set);
    integrateBasisNorms(pset_scratch);
  }

  storage_.resize(fullDataLength(basis_count_, species_set_.size()), 0.0);
}

BasisDensityEstimator::BasisDensityEstimator(const BasisDensityEstimator& other_estimator, DataScope dl)
    : BasisDensityEstimator(other_estimator)
{ storage_scope_ = dl; }

void BasisDensityEstimator::tallyContributions(const RefList<LatticeWalker>& walker_list,
                                            const RefList<ParticleSystem>& walker_particle_sets,
                                            const RefList<TrialWF>& trial_wf_refs,
                                            RngInterface<HighPrecNumber>& rng)
{
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    accumulated_weight_ += walker_list[iw].get().BranchWeight;
    evaluateBasisProduct(walker_particle_sets[iw], trial_wf_refs[iw], walker_list[iw], rng);
  }
}

void BasisDensityEstimator::declareOperatorDatasets(h5io_store& file)
{
  std::vector<int> owned_indexes(2, basis_count_);
  if constexpr (ComplexTrait<NumScalar>::value)
  {
    owned_indexes.push_back(2);
  }
  int entry_count = std::accumulate(owned_indexes.begin(), owned_indexes.end(), 1);

  int spin_block_len = 0;
  if constexpr (ComplexTrait<NumScalar>::value)
    spin_block_len = 2 * basis_count_ * basis_count_;
  else
    spin_block_len = basis_count_ * basis_count_;

  h5io_group_path h5_group_path{estimator_name_};
  h5_group_path /= "number_matrix";
  for (int s = 0; s < species_set_.size(); ++s)
  {
    hdf_descriptors_.emplace_back(h5_group_path / species_set_.speciesLabelList[s]);
    auto& oh = hdf_descriptors_.back();
    oh.set_shape(owned_indexes, s * spin_block_len);
  }
}

inline BasisDensityEstimator::WorkFloat BasisDensityEstimator::evalDensity(const SpatialLocation& r, ParticleSystem& target_particle_set)
{
  refreshBasisValues(r, target_particle_set);
  WorkFloat density_value = 0.0;
  for (int i = 0; i < basis_count_; ++i)
  {
    NumScalar b = basis_evals_[i];
    density_value += std::abs(simlib::conj(b) * b);
  }
  density_value /= basis_count_;
  return density_value;
}

inline BasisDensityEstimator::WorkFloat BasisDensityEstimator::evalSpinDensity(const SpatialLocation& r,
                                                        const WorkFloat& s,
                                                        ParticleSystem& target_particle_set)
{
  refreshSpinBasis(r, s, target_particle_set);
  WorkFloat density_value = 0.0;
  for (int i = 0; i < basis_count_; ++i)
  {
    NumScalar b = basis_evals_[i];
    density_value += std::abs(simlib::conj(b) * b);
  }
  density_value /= basis_count_;
  return density_value;
}

auto BasisDensityEstimator::evalDensityLogGrad(const SpatialLocation& r, ParticleSystem& target_particle_set)
    -> std::pair<WorkFloat, SpatialLocation>
{
  refreshBasisWithDerivs(r, target_particle_set);
  WorkFloat density_value  = 0.0;
  SpatialLocation log_grad = 0.0;
  for (int i = 0; i < basis_count_; ++i)
  {
    const GradientVec& bg = basis_grad_vecs_[i];
    NumScalar b        = basis_evals_[i];
    NumScalar bc       = simlib::conj(b);
    density_value += std::abs(bc * b);
    for (int d = 0; d < CORE_DIM; ++d)
      log_grad[d] += std::real(bc * bg[d]);
  }
  log_grad *= input_settings.get_diffusion_dt() / density_value;
  density_value /= basis_count_;
  return {density_value, log_grad};
}

auto BasisDensityEstimator::evalSpinDensityLogGrad(
    const SpatialLocation& r,
    const WorkFloat& s,
    ParticleSystem& target_particle_set) -> std::tuple<WorkFloat, SpatialLocation, WorkFloat>
{
  refreshSpinBasisWithDerivs(r, s, target_particle_set);
  WorkFloat density_value     = 0.0;
  SpatialLocation log_grad    = 0.0;
  WorkFloat spin_log_grad_out = 0.0;
  for (int i = 0; i < basis_count_; ++i)
  {
    const GradientVec& bg   = basis_grad_vecs_[i];
    const NumScalar& bsg = basis_spin_derivs_[i];
    NumScalar b          = basis_evals_[i];
    NumScalar bc         = simlib::conj(b);
    density_value += std::abs(bc * b);
    for (int d = 0; d < CORE_DIM; ++d)
      log_grad[d] += std::real(bc * bg[d]);
    spin_log_grad_out += std::real(bc * bsg);
  }
  log_grad *= input_settings.get_diffusion_dt() / density_value;
  spin_log_grad_out *= input_settings.get_diffusion_dt() / density_value;
  density_value /= basis_count_;
  return {density_value, log_grad, spin_log_grad_out};
}

void BasisDensityEstimator::accumulate(const RefList<LatticeWalker>& walker_list,
                                        const RefList<ParticleSystem>& walker_particle_sets,
                                        const RefList<TrialWF>& trial_wf_refs,
                                        const RefList<MCHamiltonian>& hamiltonian_refs,
                                        RngInterface<HighPrecNumber>& rng)
{ tallyContributions(walker_list, walker_particle_sets, trial_wf_refs, rng); }

void BasisDensityEstimator::evaluateBasisProduct(ParticleSystem& target_particle_set,
                                            TrialWF& target_wavefunction,
                                            const LatticeWalker& walker,
                                            RngInterface<HighPrecNumber>& rng)
{
  equilibrateChain(target_particle_set, rng);
  WorkFloat walker_weight = walker.BranchWeight * sample_weight_factor_;

  drawSamples(walker_weight, target_particle_set, rng);
  fillSampleBasis(sample_basis_, target_particle_set, target_wavefunction);
  fillSampleRatios(target_particle_set, target_wavefunction, particle_sample_ratios_);
  fillParticleBasis(target_particle_set, particle_basis_);

  {
    ScopedWallTimer timer_scope_guard(stage_timers_.product_timer);
    for (int s = 0; s < species_set_.size(); ++s)
    {
      Table2D<NumScalar>& species_sample_ratios     = particle_sample_ratios_[s];
      Table2D<NumScalar>& species_weighted_basis = weighted_particle_basis_[s];
      Table2D<NumScalar>& species_particle_basis     = particle_basis_[s];
      scale_columns(species_sample_ratios, per_sample_weights_, species_sample_ratios);
      matmul(species_sample_ratios, sample_basis_, species_weighted_basis);
      matmul_transB(species_particle_basis, species_weighted_basis, BASIS_DENS_[s]);
    }
  }
  {
    ScopedWallTimer timer_scope_guard(stage_timers_.tally_timer);
    const int basis_pair_total = basis_count_ * basis_count_;
    int ij                  = 0;
    for (int s = 0; s < species_set_.size(); ++s)
    {
      const Table2D<NumScalar>& NDM = BASIS_DENS_[s];
      for (int n = 0; n < basis_pair_total; ++n)
      {
        NumScalar val = NDM(n);
        storage_[ij] += std::real(val);
        ij++;
#if defined(MC_COMPLEX)
        storage_[ij] += std::imag(val);
        ij++;
#endif
      }
    }
  }
}

void BasisDensityEstimator::fillSampleRatios(ParticleSystem& target_particle_set,
                                                  TrialWF& target_wavefunction,
                                                  std::vector<Table2D<NumScalar>>& out_ratio_tables)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.fill_sample_ratios_timer);
  for (int m = 0; m < draw_count_; ++m)
  {
    if (!(!spinor_mode_)) {
      int p = 0;
      for (int s = 0; s < species_set_.size(); ++s)
        for (int n = 0; n < species_particle_counts_[s]; ++n, ++p)
        {
          target_particle_set.proposeSpinMove(p, sample_positions_[m] - target_particle_set.R[p], spin_samples_[m] - target_particle_set.spin_moves[p]);
          particle_ratios_[p] = target_wavefunction.computeRatio(target_particle_set, p);
          target_particle_set.discardMove(p);
          target_wavefunction.clearPhaseDiff();
        }
    } else {
      target_particle_set.proposeVirtualMove(sample_positions_[m]);
      target_wavefunction.computeRatiosAllToOne(target_particle_set, particle_ratios_);
    }

    int p = 0;
    for (int s = 0; s < species_set_.size(); ++s)
    {
      Table2D<NumScalar>& species_ratio_block = out_ratio_tables[s];
      for (int n = 0; n < species_particle_counts_[s]; ++n, ++p)
      {
        species_ratio_block(n, m) = simlib::conj(particle_ratios_[p]);
      }
    }
  }
}

inline void BasisDensityEstimator::refreshBasisValues(const SpatialLocation& r, ParticleSystem& target_particle_set)
{
  target_particle_set.proposeMove(0, r - target_particle_set.R[0]);
  basis_orbital_set_.evaluateValuesOnly(target_particle_set, 0, basis_evals_);
  target_particle_set.discardMove(0);
  for (int i = 0; i < basis_count_; ++i)
    basis_evals_[i] *= basis_scale_factors_[i];
}

inline void BasisDensityEstimator::refreshBasisWithDerivs(const SpatialLocation& r, ParticleSystem& target_particle_set)
{
  target_particle_set.proposeMove(0, r - target_particle_set.R[0]);
  basis_orbital_set_.evaluateVdl(target_particle_set, 0, basis_evals_, basis_grad_vecs_, basis_second_derivs_);
  target_particle_set.discardMove(0);
  for (int i = 0; i < basis_count_; ++i)
    basis_evals_[i] *= basis_scale_factors_[i];
  for (int i = 0; i < basis_count_; ++i)
    basis_grad_vecs_[i] *= basis_scale_factors_[i];
  for (int i = 0; i < basis_count_; ++i)
    basis_second_derivs_[i] *= basis_scale_factors_[i];
}

inline void BasisDensityEstimator::refreshSpinBasisWithDerivs(const SpatialLocation& r, const WorkFloat& s, ParticleSystem& target_particle_set)
{
  target_particle_set.proposeSpinMove(0, r - target_particle_set.R[0], s - target_particle_set.spin_moves[0]);
  basis_orbital_set_.evaluateVDL_spin(target_particle_set, 0, basis_evals_, basis_grad_vecs_, basis_second_derivs_,
                                    basis_spin_derivs_);
  target_particle_set.discardMove(0);
  for (int i = 0; i < basis_count_; ++i)
  {
    basis_evals_[i] *= basis_scale_factors_[i];
    basis_grad_vecs_[i] *= basis_scale_factors_[i];
    basis_second_derivs_[i] *= basis_scale_factors_[i];
    basis_spin_derivs_[i] *= basis_scale_factors_[i];
  }
}

std::unique_ptr<MeasureBase> BasisDensityEstimator::cloneForCohort() const
{
  std::size_t data_size    = storage_.size();
  auto replica_locality = storage_scope_;

  if (storage_scope_ == DataScope::rank)
  {
    replica_locality = DataScope::queue;
    data_size           = 0;
    throw std::runtime_error("There is no memory savings implementation for BasisDensityEstimator");
  }

  auto cloned_instance = std::make_unique<BasisDensityEstimator>(*this, replica_locality);
  cloned_instance->tallyData().resize(data_size, 0.0);
  return cloned_instance;
}

size_t BasisDensityEstimator::fullDataLength(const size_t n_basis_funcs, const int num_species_held)
{
  if constexpr (ComplexTrait<NumScalar>::value)
    return 2 * n_basis_funcs * n_basis_funcs * num_species_held;
  else
    return n_basis_funcs * n_basis_funcs * num_species_held;
}

void BasisDensityEstimator::beginBlock(int step_count) {}

void BasisDensityEstimator::drawSamples(const WorkFloat walker_weight,
                                             ParticleSystem& target_particle_set,
                                             RngInterface<HighPrecNumber>& rng,
                                             int step_count)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.draw_samples_timer);

  auto keep_samples = false;
  if (step_count == 0)
  {
    keep_samples  = true;
    step_count = draw_count_;
  }

  switch (input_settings.integration_method())
  {
  case QuadratureRule::REGULAR_GRID:
    fillUniformSamples(rng);
    break;
  case QuadratureRule::RANDOM_VOLUME:
    drawUniformSamples(rng);
    break;
  case QuadratureRule::DENSITY_SAMPLED:
    if (spinor_mode_)
      drawSpinDensitySamples(keep_samples, step_count, rng, target_particle_set);
    else
      drawDensitySamples(keep_samples, step_count, rng, target_particle_set);
    break;
  }

  if (keep_samples)
  {
    if (draw_mode_ == DrawMode::MARKOV_CHAIN)
      per_sample_weights_ *= walker_weight;
    else
    {
      std::fill(per_sample_weights_.begin(), per_sample_weights_.end(), walker_weight);
    }
  }

  if (input_settings.get_sample_stats() && omp_get_thread_num() == 0)
  {
    SpatialLocation sample_coord_min  = std::numeric_limits<WorkFloat>::max();
    SpatialLocation outermost_radius  = -std::numeric_limits<WorkFloat>::max();
    SpatialLocation sample_coord_mean = 0.0;
    SpatialLocation sample_coord_std  = 0.0;
    for (int s = 0; s < sample_positions_.size(); ++s)
      for (int d = 0; d < CORE_DIM; ++d)
      {
        WorkFloat rd = sample_positions_[s][d];
        sample_coord_min[d] = std::min(sample_coord_min[d], rd);
        outermost_radius[d] = std::max(outermost_radius[d], rd);
        sample_coord_mean[d] += rd;
        sample_coord_std[d] += rd * rd;
      }
    sample_coord_mean /= sample_positions_.size();
    sample_coord_std /= sample_positions_.size();
    for (int d = 0; d < CORE_DIM; ++d)
      sample_coord_std[d] = std::sqrt(sample_coord_std[d] - sample_coord_mean[d] * sample_coord_mean[d]);
    run_log() << "\nrsamples properties:" << std::endl;
    run_log() << "  sample_coord_min  = " << sample_coord_min << std::endl;
    run_log() << "  outermost_radius  = " << outermost_radius << std::endl;
    run_log() << "  sample_coord_mean = " << sample_coord_mean << std::endl;
    run_log() << "  sample_coord_std  = " << sample_coord_std << std::endl;
  }
}

inline void BasisDensityEstimator::fillUniformSamples(RngInterface<HighPrecNumber>& rng)
{
  SpatialLocation rp;
  SpatialLocation grid_offset = 0.0;
  WorkFloat du         = input_settings.get_grid_scale() / input_settings.anchorPoints();
  for (int d = 0; d < CORE_DIM; ++d)
    grid_offset[d] += rng() * du;
  for (int s = 0; s < draw_count_; ++s)
  {
    int residual_index = s;
    for (int d = 0; d < CORE_DIM - 1; ++d)
    {
      int ind = residual_index / grid_strides_[d];
      rp[d]   = ind * du + grid_offset[d];
      residual_index -= ind * grid_strides_[d];
    }
    rp[CORE_DIM - 1] = residual_index * du + grid_offset[CORE_DIM - 1];
    sample_positions_[s]      = sim_cell_.toEuclidean(rp) + box_origin_;
  }
}

inline void BasisDensityEstimator::drawUniformSamples(RngInterface<HighPrecNumber>& rng)
{
  SpatialLocation rp;
  for (int s = 0; s < draw_count_; ++s)
  {
    for (int d = 0; d < CORE_DIM; ++d)
      rp[d] = input_settings.get_grid_scale() * rng();
    sample_positions_[s] = sim_cell_.toEuclidean(rp) + box_origin_;
  }
}

inline void BasisDensityEstimator::drawDensitySamples(bool keep_samples,
                                                           int step_count,
                                                           RngInterface<HighPrecNumber>& rng,
                                                           ParticleSystem& target_particle_set)
{
  const auto diffusion_dt = input_settings.get_diffusion_dt();
  WorkFloat sqt            = std::sqrt(diffusion_dt);
  WorkFloat ot             = 1.0 / diffusion_dt;
  SpatialLocation r          = pos_cur_;
  SpatialLocation d          = log_grad_cur_;
  WorkFloat rho            = density_cur_;
  for (int s = 0; s < step_count; ++s)
  {
    attempted_moves_++;
    SpatialLocation rp;
    SpatialLocation dp;
    SpatialLocation ds;
    WorkFloat rho_proposed;
    WorkFloat ratio;
    WorkFloat AcceptProb;
    SpatialLocation gauss_step = sampleGaussStep(sqt, rng);
    if (!(input_settings.get_use_log_grad())) {
      rp = r + gauss_step;
      rho_proposed = evalDensity(rp, target_particle_set);
      ratio = rho_proposed / rho;
      AcceptProb  = ratio;
    } else {
      rp = r + gauss_step + d;
      std::tie(rho_proposed, dp) = evalDensityLogGrad(rp, target_particle_set);
      ratio = rho_proposed / rho;
      ds    = dp + d;
      AcceptProb  = ratio * std::exp(-ot * (dot(gauss_step, ds) + .5 * dot(ds, ds)));
    }
    if (rng() < AcceptProb)
    {
      r   = rp;
      d   = dp;
      rho = rho_proposed;
      accepted_moves_++;
    }
    if (keep_samples)
    {
      sample_positions_[s]        = r;
      per_sample_weights_[s] = 1.0 / rho;
    }
  }
  accepted_fraction_ = WorkFloat(accepted_moves_) / attempted_moves_;

  if (input_settings.get_report_accept_frac() && omp_get_thread_num() == 0)
    run_log() << "dm1b  acceptance_ratio = " << accepted_fraction_ << std::endl;

  pos_cur_  = r;
  log_grad_cur_  = d;
  density_cur_ = rho;
}

inline void BasisDensityEstimator::drawSpinDensitySamples(bool keep_samples,
                                                                   int step_count,
                                                                   RngInterface<HighPrecNumber>& rng,
                                                                   ParticleSystem& target_particle_set)
{
  const auto diffusion_dt = input_settings.get_diffusion_dt();
  WorkFloat sqt            = std::sqrt(diffusion_dt);
  WorkFloat ot             = 1.0 / diffusion_dt;
  SpatialLocation r          = pos_cur_;
  SpatialLocation d          = log_grad_cur_;
  WorkFloat rho            = density_cur_;
  for (int s = 0; s < step_count; ++s)
  {
    attempted_moves_++;
    SpatialLocation rp;
    SpatialLocation dp;
    SpatialLocation ds;
    WorkFloat rho_proposed;
    WorkFloat ratio;
    WorkFloat AcceptProb;
    SpatialLocation gauss_step = sampleGaussStep(sqt, rng);

    WorkFloat spin_proposed;
    WorkFloat spin_log_grad_new = 0;
    WorkFloat spin_diffusion_delta  = sampleSpinStep(sqt, rng);
    if (!(input_settings.get_use_log_grad())) {
      rp    = r + gauss_step;
      spin_proposed = spin_cur_ + spin_diffusion_delta;
      rho_proposed = evalSpinDensity(rp, spin_proposed, target_particle_set);
      ratio = rho_proposed / rho;
      AcceptProb  = ratio;
    } else {
      rp    = r + gauss_step + d;
      spin_proposed = spin_cur_ + spin_diffusion_delta + spin_log_grad_cur_;
      std::tie(rho_proposed, dp, spin_log_grad_new) = evalSpinDensityLogGrad(rp, spin_proposed, target_particle_set);
      ratio        = rho_proposed / rho;
      ds           = dp + d;
      auto spin_grad_total = spin_log_grad_new + spin_log_grad_cur_;
      AcceptProb         = ratio * std::exp(-ot * (dot(gauss_step, ds) + .5 * dot(ds, ds))) *
          std::exp(-ot * (spin_diffusion_delta * spin_grad_total) + 0.5 * spin_grad_total * spin_grad_total);
    }
    if (rng() < AcceptProb)
    {
      r       = rp;
      d       = dp;
      spin_cur_  = spin_proposed;
      spin_log_grad_cur_ = spin_log_grad_new;
      rho     = rho_proposed;
      accepted_moves_++;
    }
    if (keep_samples)
    {
      sample_positions_[s]        = r;
      per_sample_weights_[s] = 1.0 / rho;
      spin_samples_[s]        = spin_cur_;
    }
  }
  accepted_fraction_ = WorkFloat(accepted_moves_) / attempted_moves_;

  if (input_settings.get_report_accept_frac() && omp_get_thread_num() == 0)
    run_log() << "dm1b  acceptance_ratio = " << accepted_fraction_ << std::endl;

  pos_cur_  = r;
  log_grad_cur_  = d;
  density_cur_ = rho;
}

BasisDensityEstimator::SpatialLocation BasisDensityEstimator::sampleGaussStep(const WorkFloat sqt, RngInterface<HighPrecNumber>& rng)
{
  SpatialLocation gauss_step;
  fillGaussianArray(&gauss_step[0], CORE_DIM, rng);
  gauss_step *= sqt;
  return gauss_step;
}

BasisDensityEstimator::WorkFloat BasisDensityEstimator::sampleSpinStep(const WorkFloat sqt, RngInterface<HighPrecNumber>& rng)
{
  WorkFloat gauss_step;
  fillGaussianArray(&gauss_step, 1, rng);
  gauss_step *= sqt;
  return gauss_step;
}

void BasisDensityEstimator::fillParticleBasis(ParticleSystem& target_particle_set, std::vector<Table2D<NumScalar>>& out_particle_basis)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.fill_particle_basis_timer);
  int p = 0;
  for (int s = 0; s < species_set_.size(); ++s)
  {
    int nb              = 0;
    Table2D<NumScalar>& species_basis_block = out_particle_basis[s];
    for (int n = 0; n < species_particle_counts_[s]; ++n, ++p)
    {
      if (spinor_mode_)
        refreshSpinBasis(target_particle_set.R[p], target_particle_set.spin_moves[p], target_particle_set);
      else
        refreshBasisValues(target_particle_set.R[p], target_particle_set);
      for (int b = 0; b < basis_count_; ++b, ++nb)
        species_basis_block(nb) = simlib::conj(basis_evals_[b]);
    }
  }
}

void BasisDensityEstimator::fillSampleBasis(Table2D<NumScalar>& out_sample_basis,
                                                 ParticleSystem& target_particle_set,
                                                 TrialWF& target_wavefunction)
{
  ScopedWallTimer timer_scope_guard(stage_timers_.fill_sample_basis_timer);
  int mb = 0;
  for (int m = 0; m < draw_count_; ++m)
  {
    if (spinor_mode_)
      refreshSpinBasis(sample_positions_[m], spin_samples_[m], target_particle_set);
    else
      refreshBasisValues(sample_positions_[m], target_particle_set);
    for (int b = 0; b < basis_count_; ++b, ++mb)
      out_sample_basis(mb) = basis_evals_[b];
  }
}

inline void BasisDensityEstimator::refreshSpinBasis(const SpatialLocation& r, const WorkFloat& s, ParticleSystem& target_particle_set)
{
  target_particle_set.proposeSpinMove(0, r - target_particle_set.R[0], s - target_particle_set.spin_moves[0]);
  basis_orbital_set_.evaluateValuesOnly(target_particle_set, 0, basis_evals_);
  target_particle_set.discardMove(0);
  for (int i = 0; i < basis_count_; ++i)
    basis_evals_[i] *= basis_scale_factors_[i];
}

void BasisDensityEstimator::equilibrateChain(ParticleSystem& target_particle_set, RngInterface<HighPrecNumber>& rng)
{
  if (draw_mode_ != DrawMode::MARKOV_CHAIN || equilibrated_)
    return;

  pos_cur_ = sampleGaussStep(std::sqrt(input_settings.get_diffusion_dt()), rng);
  pos_cur_ += box_midpoint_;
  if (!spinor_mode_)
    std::tie(density_cur_, log_grad_cur_) = evalDensityLogGrad(pos_cur_, target_particle_set);
  else
  {
    spin_cur_ = sampleSpinStep(std::sqrt(input_settings.get_diffusion_dt()), rng);
    std::tie(density_cur_, log_grad_cur_, spin_log_grad_cur_) =
        evalSpinDensityLogGrad(pos_cur_, spin_cur_, target_particle_set);
  }

  const int equilibration_count = input_settings.get_burn_in_samples();
  drawSamples(1.0, target_particle_set, rng, (!(equilibration_count == 0) ? (equilibration_count) : (draw_count_)));
  equilibrated_ = true;
}

inline void BasisDensityEstimator::integrateBasisNorms(ParticleSystem& target_particle_set)
{
  int norm_grid_points = std::max(200, input_settings.anchorPoints());
  int norm_grid_total = pow(norm_grid_points, CORE_DIM);
  WorkFloat du   = input_settings.get_grid_scale() / norm_grid_points;
  WorkFloat dV   = grid_volume_ / norm_grid_total;
  SpatialLocation rp;
  Vector<NumScalar> norm_integrals;
  std::array<int, CORE_DIM> index_multipliers;
  index_multipliers[0] = pow(norm_grid_points, CORE_DIM - 1);
  for (int d = 1; d < CORE_DIM; ++d)
    index_multipliers[d] = index_multipliers[d - 1] / norm_grid_points;
  norm_integrals.resize(basis_count_);
  for (int i = 0; i < basis_count_; ++i)
    norm_integrals[i] = 0.0;
  std::fill(basis_scale_factors_.begin(), basis_scale_factors_.end(), 1.0);
  for (int p = 0; p < norm_grid_total; ++p)
  {
    int residual_index = p;
    for (int d = 0; d < CORE_DIM - 1; ++d)
    {
      int ind = residual_index / index_multipliers[d];
      rp[d]   = ind * du + du / 2;
      residual_index -= ind * index_multipliers[d];
    }
    rp[CORE_DIM - 1] = residual_index * du + du / 2;
    rp                = sim_cell_.toEuclidean(rp) + box_origin_;
    refreshBasisValues(rp, target_particle_set);
    for (int i = 0; i < basis_count_; ++i)
      norm_integrals[i] += simlib::conj(basis_evals_[i]) * basis_evals_[i] * dV;
  }
  for (int i = 0; i < basis_count_; ++i)
    basis_scale_factors_[i] = 1.0 / std::sqrt(std::real(norm_integrals[i]));
}

}
