
#ifndef SIMLIB_BASIS_DENSITY_ESTIMATOR_H
#define SIMLIB_BASIS_DENSITY_ESTIMATOR_H

#include <vector>
#include <functional>
#include <tuple>
#include <utility>

#include "Measurements/MeasureBase.h"
#include "type_traits/complex_support.hpp"
#include "MCWaveFunctions/OrbitalSets/CompositeOrbitalSet.h"
#include "ParticleCommon/RandomFiller.h"
#include "MCWaveFunctions/OrbitalSets/OrbitalSetBuilderFactory.h"
#include "Inputs/SpatialDensityGridInput.h"
#include "CoreContainers/CoreMatrix.h"
#include <SpeciesRegistry.h>
#include <EngineRng.h>

namespace simlib
{

namespace test_hooks
{
template<typename T>
class BasisDensityEstimatorTests;
}

class BasisDensityEstimator : public MeasureBase
{
public:
  using NumScalar         = MCTraits::ValueType;
  using PreciseValue = MCTraits::FullValue;
  using WorkFloat          = RealOf<NumScalar>;
  using HighPrecNumber  = RealOf<PreciseValue>;
  using GradientVec          = FixedVector<NumScalar, CORE_DIM>;
  using SpatialLocation      = MCTraits::PointVec;

  using EvalStrategy  = SpatialDensityGridInput::EvalStrategy;
  using QuadratureRule = SpatialDensityGridInput::QuadratureRule;
  using OrbitalByName     = ORBITALSet::OrbitalByName;
  using OrbitalSetClones  = std::vector<std::unique_ptr<ORBITALSet>>;

  enum class DrawMode
  {
    FIXED_WEIGHT,
    MARKOV_CHAIN,
    UNSAMPLED
  };

private:
  SpatialDensityGridInput input_settings;
  PeriodicCell sim_cell_;
  SpeciesRegistry species_set_;

  size_t draw_count_;
  DrawMode draw_mode_;
  SpatialLocation box_midpoint_;
  SpatialLocation box_origin_;
  WorkFloat grid_volume_;
  bool pbc_enabled_;

  CompositeOrbitalSet<NumScalar> basis_orbital_set_;
  Vector<NumScalar> basis_evals_;
  Vector<NumScalar> basis_scale_factors_;
  Vector<GradientVec> basis_grad_vecs_;
  Vector<NumScalar> basis_second_derivs_;
  Vector<NumScalar> basis_spin_derivs_;
  std::vector<SpatialLocation> sample_positions_;
  std::vector<WorkFloat> spin_samples_;
  Vector<WorkFloat> per_sample_weights_;
  int basis_count_;
  std::vector<int> species_particle_counts_;
  std::vector<std::string> species_labels_;
  std::vector<NumScalar> particle_ratios_;

  std::vector<Table2D<NumScalar>> particle_basis_;
  std::vector<Table2D<NumScalar>> particle_sample_ratios_;
  std::vector<Table2D<NumScalar>> weighted_particle_basis_, BASIS_DENS_;
  Table2D<NumScalar> sample_basis_;

  int attempted_moves_ = 0;
  int accepted_moves_ = 0;
  WorkFloat accepted_fraction_ = 0.0;
  int grid_strides_[CORE_DIM];
  bool equilibrated_ = false;

  WorkFloat sample_weight_factor_ = 1.0;

  SpatialLocation pos_cur_;
  SpatialLocation log_grad_cur_;
  WorkFloat density_cur_ = 0.0;

  WorkFloat spin_cur_  = 0.0;
  WorkFloat spin_log_grad_cur_ = 0.0;
  const bool spinor_mode_;

public:
  BasisDensityEstimator(SpatialDensityGridInput&& estimator_input,
                         const PeriodicCell& sim_cell,
                         const SpeciesRegistry& species_info,
                         const OrbitalByName& orbital_map,
                         const ParticleSystem& target_particle_set);

  BasisDensityEstimator(const BasisDensityEstimator& other_estimator, DataScope dl);

  std::unique_ptr<MeasureBase> cloneForCohort() const override;

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<HighPrecNumber>& rng) override;

  void beginBlock(int step_count) override;

  void declareOperatorDatasets(h5io_store& file) override;

private:
  BasisDensityEstimator(const BasisDensityEstimator& other_estimator) = default;

  static OrbitalSetClones cloneOrbitalSets(const OrbitalByName& orbital_map,
                                           const std::vector<std::string>& orbital_names);

  void tallyContributions(const RefList<LatticeWalker>& walker_list,
                      const RefList<ParticleSystem>& walker_particle_sets,
                      const RefList<TrialWF>& trial_wf_refs,
                      RngInterface<HighPrecNumber>& rng);

  size_t fullDataLength(size_t n_basis_funcs, int species_tally);
  void integrateBasisNorms(ParticleSystem& target_particle_set);
  void print_report(const std::string& pad = "");

  void evaluateBasisProduct(ParticleSystem& target_particle_set,
                      TrialWF& target_wavefunction,
                      const LatticeWalker& walker,
                      RngInterface<HighPrecNumber>& rng);
  void drawSamples(const WorkFloat walker_weight, ParticleSystem& target_particle_set, RngInterface<HighPrecNumber>& rng, int step_count = 0);
  void fillUniformSamples(RngInterface<HighPrecNumber>& rng);
  void drawUniformSamples(RngInterface<HighPrecNumber>& rng);
  void drawDensitySamples(bool keep_samples, int step_count, RngInterface<HighPrecNumber>& rng, ParticleSystem& target_particle_set);

  void drawSpinDensitySamples(bool keep_samples, int step_count, RngInterface<HighPrecNumber>& rng, ParticleSystem& target_particle_set);

  void fillSampleRatios(ParticleSystem& target_particle_set,
                            TrialWF& target_wavefunction,
                            std::vector<Table2D<NumScalar>>& species_sample_ratios);
  SpatialLocation sampleGaussStep(const WorkFloat sqt, RngInterface<HighPrecNumber>& rng);

  WorkFloat sampleSpinStep(const WorkFloat sqt, RngInterface<HighPrecNumber>& rng);

  WorkFloat evalDensity(const SpatialLocation& r, ParticleSystem& target_particle_set);
  WorkFloat evalSpinDensity(const SpatialLocation& r, const WorkFloat& s, ParticleSystem& target_particle_set);
  std::pair<WorkFloat, SpatialLocation> evalDensityLogGrad(const SpatialLocation& r, ParticleSystem& target_particle_set);
  std::tuple<WorkFloat, SpatialLocation, WorkFloat> evalSpinDensityLogGrad(const SpatialLocation& r,
                                                                           const WorkFloat& s,
                                                                           ParticleSystem& target_particle_set);

  void fillSampleBasis(Table2D<NumScalar>& out_sample_basis, ParticleSystem& target_particle_set, TrialWF& target_wavefunction);
  void fillParticleBasis(ParticleSystem& target_particle_set, std::vector<Table2D<NumScalar>>& out_particle_basis);

  void refreshBasisValues(const SpatialLocation& r, ParticleSystem& target_particle_set);
  void refreshSpinBasis(const SpatialLocation& r, const WorkFloat& s, ParticleSystem& target_particle_set);
  void refreshBasisWithDerivs(const SpatialLocation& r, ParticleSystem& target_particle_set);
  void refreshSpinBasisWithDerivs(const SpatialLocation& r, const WorkFloat& s, ParticleSystem& target_particle_set);
  void equilibrateChain(ParticleSystem& target_particle_set, RngInterface<HighPrecNumber>& rng);

  struct BasisDensityTimers
  {
    WallTimer& eval_total_timer;
    WallTimer& draw_samples_timer;
    WallTimer& fill_sample_basis_timer;
    WallTimer& fill_sample_ratios_timer;
    WallTimer& fill_particle_basis_timer;
    WallTimer& product_timer;
    WallTimer& tally_timer;
    BasisDensityTimers(const std::string& prefix)
        : eval_total_timer(allocGlobalTimer(prefix + "Eval", timer_level_detailed)),
          draw_samples_timer(allocGlobalTimer(prefix + "GenSamples", timer_level_detailed)),
          fill_sample_basis_timer(allocGlobalTimer(prefix + "GenSampleBasis", timer_level_detailed)),
          fill_sample_ratios_timer(allocGlobalTimer(prefix + "GenSampleRatios", timer_level_detailed)),
          fill_particle_basis_timer(allocGlobalTimer(prefix + "GenParticleBasis", timer_level_detailed)),
          product_timer(allocGlobalTimer(prefix + "MatrixProducts", timer_level_detailed)),
          tally_timer(allocGlobalTimer(prefix + "Accumulate", timer_level_detailed))
    {}
  };

  BasisDensityTimers stage_timers_;

public:
  template<typename T>
  friend class test_hooks::BasisDensityEstimatorTests;
};
}

#endif
