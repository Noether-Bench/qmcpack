
#ifndef SIMLIB_SPINGRIDESTIMATOR_H
#define SIMLIB_SPINGRIDESTIMATOR_H

#include "Inputs/SpinGridInput.h"

#include <limits>
#include <optional>
#include <vector>

#include "ConfigDefs.h"
#include "MeasureBase.h"
#include "Collections/CoreContainers/FixedVector.h"

namespace simlib
{
class SpeciesRegistry;
namespace test_hooks
{
class SpinGridEstimatorTests;
}
class SpinGridEstimator : public MeasureBase
{
public:
  using MCTRAITS             = MCTraits;
  using FullReal = MCTRAITS::FullReal;

  SpinGridEstimator(SpinGridInput&& sdi,
                 const PeriodicCell& system_lattice,
                 const SpeciesRegistry& species_info,
                 const DataScope dl = DataScope::cohort);

  SpinGridEstimator(const SpinGridEstimator& sdn, DataScope dl);

  void beginBlock(int step_count) override;

  std::unique_ptr<MeasureBase> cloneForCohort() const override;

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<FullReal>& rng) override;

  void merge_tallies(const RefList<MeasureBase>& source_estimators) override;

  void declareOperatorDatasets(h5io_store& file) override;

private:
  SpinGridEstimator(const SpinGridEstimator& sdn) = default;
  static std::vector<int> getSpeciesCounts(const SpeciesRegistry& species_info);
  size_t packedDataCount() const override;
  void addWeightToGrid(size_t point, MCTRAITS::WorkFloatType walker_weight);


  bool getRegionPointOpen(const MCTRAITS::PointVec& position, size_t& point) const;
  bool getWrappedRegionPoint(const MCTRAITS::PointVec& position, size_t& point) const;

  struct RegionBounds
  {
    MCTRAITS::PointVec lo;
    MCTRAITS::PointVec hi;
  };

  bool getRegionPointPeriodic(const MCTRAITS::PointVec& position,
                                                          const RegionBounds& unit_bounds,
                                                          size_t& point) const;

  RegionBounds getRegionBounds() const;


  void reset();
  void print_report(const std::string& pad);

  const SpinGridInput input_settings;
  const SpeciesRegistry& species_set_;
  const std::vector<int> species_population_;

  static constexpr FullReal wrapping_coordinate_tolerance = 64 * std::numeric_limits<MCTRAITS::WorkFloatType>::epsilon();
  static constexpr FullReal wrapping_fit_absolute_tolerance = wrapping_coordinate_tolerance;
  static constexpr FullReal wrapping_fit_relative_tolerance =
      64 * std::numeric_limits<FullReal>::epsilon();


  struct WrappedRegionCell
  {
    MCTRAITS::PointVec corner_frac;
    PeriodicCell lattice_frac;
  };

  struct InstanceSettings
  {
    std::optional<PeriodicCell> region_lattice;
    SpinGridInput::ResolvedGeometry derived_settings;
    MCTRAITS::PointVec implicit_corner_frac;
    std::optional<WrappedRegionCell> wrapped_region_cell;
  };

  static InstanceSettings buildInstanceSettings(const SpinGridInput& input, const PeriodicCell& system_lattice);

  static std::optional<WrappedRegionCell> makeWrappedRegion(
      const SpinGridInput& input,
      const PeriodicCell& system_lattice,
      const std::optional<PeriodicCell>& region_lattice,
      const MCTRAITS::PointVec& region_origin);

  const PeriodicCell& system_lattice_;
  const InstanceSettings instance_settings_;

  friend class test_hooks::SpinGridEstimatorTests;
};

}

#endif
