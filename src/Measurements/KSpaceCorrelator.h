
#ifndef SIMLIB_KSPACECORRELATOR_H
#define SIMLIB_KSPACECORRELATOR_H

#include "MeasureBase.h"
#include "type_traits/template_kinds.hpp"
#include <ParticleSystemPool.h>
#include "Inputs/KSpaceCorrelatorInput.h"

namespace simlib
{
namespace test_hooks
{
class KSpaceCorrelatorAccess;
}

class KSpaceCorrelator : public MeasureBase
{
public:
  using MCTRAITS         = MCTraits;
  using WorkFloat         = MCTRAITS::WorkFloatType;
  using HighPrecNumber = MCTRAITS::FullReal;
  using KPt          = FixedVector<WorkFloat, MCTraits::DIM>;
  using ParticleSetCatalog       = typename ParticleSystemPool::SystemMap;

  KSpaceCorrelator(const KSpaceCorrelatorInput& sfi,
                           const ParticleSetCatalog& PSP,
                           DataScope storage_scope = DataScope::cohort);

  KSpaceCorrelator(const KSpaceCorrelator& sfe, DataScope dl);

  void accumulate(const RefList<LatticeWalker>& walker_list,
                  const RefList<ParticleSystem>& walker_particle_sets,
                  const RefList<TrialWF>& trial_wf_refs,
                  const RefList<MCHamiltonian>& hamiltonian_refs,
                  RngInterface<HighPrecNumber>& rng) override;

  void scaleByWeight(WorkFloat inverseWeight) override;

  void beginBlock(int step_count) override;

  OwnedPtr<MeasureBase> cloneForCohort() const override;

  void serializeToBuffer(PackedBuffer<WorkFloat>& buffer) const override;
  void deserializeFromBuffer(PackedBuffer<WorkFloat>& buffer) override;
  void declareOperatorDatasets(h5io_store& file) override;

  void write(h5io_store& file) override;
  void merge_tallies(const RefList<MeasureBase>& erased_operator_list) override;
  long long getKPointTotal() { return kpoint_count_; }
  const auto& getKVectors() const { return ion_set_.getSystemCell().getKVectors(); };
  const ParticleSystem& findParticleSet(const ParticleSetCatalog& set_pool, const std::string& particle_set_label) const;
  void zero() override;

  const Vector<WorkFloat>& getElecStructFactor() const { return elec_struct_factor_; }
  const Vector<std::complex<WorkFloat>>& getElecDensityK() const { return elec_density_k_; }

private:
  KSpaceCorrelator(const KSpaceCorrelatorInput& sfi,
                           const ParticleSystem& ion_set,
                           const ParticleSystem& elec_set,
                           DataScope storage_scope = DataScope::cohort);

  KSpaceCorrelator(const KSpaceCorrelator& other_estimator) = default;

  KSpaceCorrelatorInput input_settings;
  const ParticleSystem& elec_set_;
  const int elec_species_count_;
  const ParticleSystem& ion_set_;
  const int ion_species_count_;

  const long long kpoint_count_;

  std::vector<int> shell_offsets_;

  std::vector<WorkFloat> shell_magnitudes_;

  std::vector<WorkFloat> inv_shell_degeneracy_;

  Vector<WorkFloat> elec_struct_factor_;
  Vector<std::complex<WorkFloat>> elec_density_k_;

  Vector<WorkFloat> total_density_re_;
  Vector<WorkFloat> total_density_im_;

  std::size_t append_elec_density_offset_{0};
  std::size_t append_struct_factor_offset_{0};

public:
  friend class test_hooks::KSpaceCorrelatorAccess;
};

}

#endif
