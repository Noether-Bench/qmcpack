
#ifndef SIMLIB_MAGNETISM_GRID_H
#define SIMLIB_MAGNETISM_GRID_H

#include <vector>
#include <functional>

#include "Measurements/MeasureBase.h"
#include "type_traits/complex_support.hpp"
#include "ParticleCommon/RandomFiller.h"
#include <SpeciesRegistry.h>
#include <EngineRng.h>
#include "Measurements/Inputs/MagnetismGridInput.h"

namespace simlib
{
namespace test_hooks
{
class MagnetismGridTests;
}
class MagnetismGrid : public MeasureBase
{
public:
  using NumScalar              = MCTraits::ValueType;
  using PreciseValue      = MCTraits::FullValue;
  using WorkFloat               = RealOf<NumScalar>;
  using HighPrecNumber       = RealOf<PreciseValue>;
  using GradientVec               = FixedVector<NumScalar, CORE_DIM>;
  using SpatialLocation           = MCTraits::PointVec;
  using QuadratureRule         = MagnetismGridInput::QuadratureRule;
  static constexpr int DIM = MCTraits::DIM;

  MagnetismGrid(MagnetismGridInput&& min, const PeriodicCell& sim_cell);
  MagnetismGrid(const MagnetismGrid& source_estimator, DataScope dl);

  void beginBlock(int step_count) override;

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<HighPrecNumber>& rng) override;

  void merge_tallies(const RefList<MeasureBase>& source_estimators) override;
  size_t packedDataCount() const override;
  std::unique_ptr<MeasureBase> cloneForCohort() const override;
  void declareOperatorDatasets(h5io_store& file) override;

  NumScalar integrateSpinSamples(const std::vector<NumScalar>& integrand_grid) const;

private:
  MagnetismGrid(const MagnetismGrid& source_estimator) = default;


  void evaluateSpinIntegrand(ParticleSystem& particle_set,
                             TrialWF& wfn,
                             const int iat,
                             std::vector<NumScalar>& sx,
                             std::vector<NumScalar>& sy,
                             std::vector<NumScalar>& sz);

  NumScalar integrateParabolic(const std::vector<NumScalar>& integrand_grid, WorkFloat grid_spacing) const;


  void buildSampleGrid(std::vector<WorkFloat>& sample_grid) const;

  void fillUniformSamples(std::vector<WorkFloat>& sample_grid, const WorkFloat start, const WorkFloat grid_end_value) const;


  void fillRandomSamples(std::vector<WorkFloat>& sample_grid, RngInterface<HighPrecNumber>& rng, WorkFloat start, WorkFloat grid_end_value) const;

  size_t locateBin(const SpatialLocation& r, const unsigned int axis_coord) const;
  MagnetismGridInput input_settings;
  QuadratureRule quadrature_rule_;
  PeriodicCell sim_cell_;
  SpatialLocation box_origin_;
  SpatialLocation box_midpoint_;
  FixedVector<int, DIM> bin_grid_shape_;
  FixedVector<int, DIM> strides_;
  size_t grid_point_count_;
  int sample_total_;

  friend class test_hooks::MagnetismGridTests;
};
}
#endif
