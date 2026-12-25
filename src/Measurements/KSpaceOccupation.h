
#ifndef SIMLIB_KSPACE_OCCUPATION_H
#define SIMLIB_KSPACE_OCCUPATION_H
#include <vector>

#include "ConfigDefs.h"
#include "MeasureBase.h"
#include "Collections/CoreContainers/FixedVector.h"

#include "Inputs/KSpaceOccupationInput.h"


namespace simlib
{
namespace test_hooks
{
class KSpaceOccupationTests;
}
class KSpaceOccupation : public MeasureBase
{
public:
  using WorkFloatType    = MCTraits::WorkFloatType;
  using ComplexNum = MCTraits::ComplexNum;
  using ValueType   = MCTraits::ValueType;
  using PointVec     = MCTraits::PointVec;

  const KSpaceOccupationInput input_settings;
  const PointVec k_twist;
  const PeriodicCell sim_cell;
  const WorkFloatType norm_occupation;
  std::vector<PointVec> kCartList;
  std::vector<int> kMultiplicity;

  std::vector<PointVec> virtPos;
  std::vector<ValueType> trial_ratios;
  Table2D<ValueType> wf_ratios_all;
  Vector<WorkFloatType> k_dot_r;
  SoaStorage<WorkFloatType, 2> k_phasors;
  std::vector<SoaStorage<WorkFloatType, 2>> sample_phasors;
  simd_vector<WorkFloatType> momentum_occupation;

public:
  KSpaceOccupation(KSpaceOccupationInput&& mdi,
                       size_t np,
                       const PointVec& k_twist,
                       const PeriodicCell& sim_cell,
                       DataScope dl = DataScope::cohort);

  KSpaceOccupation(const KSpaceOccupation& md, DataScope dl);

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
  KSpaceOccupation(const KSpaceOccupation& md) = default;

  friend class test_hooks::KSpaceOccupationTests;
};

}

#endif
