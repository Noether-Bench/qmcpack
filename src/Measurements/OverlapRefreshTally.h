
#ifndef SIMLIB_OVERLAPREFRESHTALLY_H
#define SIMLIB_OVERLAPREFRESHTALLY_H
#include <vector>

#include "ConfigDefs.h"
#include "MeasureBase.h"
#include "Collections/CoreContainers/FixedVector.h"

#include "Inputs/OverlapRefreshTallyInput.h"


namespace simlib
{
class OverlapRefreshTally : public MeasureBase
{
public:
  using WorkFloatType    = MCTraits::WorkFloatType;
  using ComplexNum = MCTraits::ComplexNum;
  using ValueType   = MCTraits::ValueType;
  using PointVec     = MCTraits::PointVec;


  enum wave_kind
  {
    multi_det_kind = 0,
    single_det_rotated,
    wf_kind_none
  };

  const OverlapRefreshTallyInput input_settings;

  Vector<ValueType> determinant_ratios;

  wave_kind active_wave_kind;

  const bool use_param_gradient;


public:
  OverlapRefreshTally(OverlapRefreshTallyInput&& inp,
                     const TrialWF& wfn,
                     DataScope dl = DataScope::cohort);

  OverlapRefreshTally(const OverlapRefreshTally& sh, DataScope dl);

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
  OverlapRefreshTally(const OverlapRefreshTally& md) = default;
};

}

#endif
