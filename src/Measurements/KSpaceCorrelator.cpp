
#include "KSpaceCorrelator.h"
#include "Inputs/KSpaceCorrelatorInput.h"
#include "ParticleSystem.h"
#include <FarField/FourierDensity.h>

namespace simlib
{

KSpaceCorrelator::KSpaceCorrelator(const KSpaceCorrelatorInput& sfi,
                                                   const ParticleSetCatalog& particle_set_pool,
                                                   DataScope storage_scope)
    : KSpaceCorrelator(sfi,
                               findParticleSet(particle_set_pool, sfi.get_source_pset()),
                               findParticleSet(particle_set_pool, sfi.get_target_pset()),
                               storage_scope)
{}

KSpaceCorrelator::KSpaceCorrelator(const KSpaceCorrelatorInput& sfi,
                                                   const ParticleSystem& ion_set,
                                                   const ParticleSystem& elec_set,
                                                   DataScope storage_scope)
    : MeasureBase(storage_scope, sfi.get_name(), std::string{KSpaceCorrelatorInput::type_label}),
      input_settings(sfi),
      elec_set_(elec_set),
      elec_species_count_(elec_set_.speciesRegistry().particleCount()),
      ion_set_(ion_set),
      ion_species_count_(ion_set_.speciesRegistry().particleCount()),
      kpoint_count_(ion_set.getSystemCell().getKVectors().getKPointCount()),
      shell_offsets_(ion_set.getSystemCell().getKVectors().getShellOffsets())
{
  int kshell_total = shell_offsets_.size() - 1;

  total_density_re_.resize(kpoint_count_);
  total_density_im_.resize(kpoint_count_);
  elec_struct_factor_.resize(kpoint_count_);
  elec_density_k_.resize(kpoint_count_);
  storage_.resize(3 * kpoint_count_);
  shell_magnitudes_.resize(kshell_total);
  inv_shell_degeneracy_.resize(kshell_total);
  for (int ks = 0; ks < kshell_total; ks++)
  {
    shell_magnitudes_[ks] = std::sqrt(elec_set.getSystemCell().getKVectors().getKMagSquared()[shell_offsets_[ks]]);
    inv_shell_degeneracy_[ks] = 1.0 / static_cast<WorkFloat>(shell_offsets_[ks + 1] - shell_offsets_[ks]);
  };
}

KSpaceCorrelator::KSpaceCorrelator(const KSpaceCorrelator& sfe, DataScope dl)
    : simlib::KSpaceCorrelator(sfe)
{
  storage_scope_ = dl;
}

void KSpaceCorrelator::accumulate(const RefList<LatticeWalker>& walker_list,
                                          const RefList<ParticleSystem>& walker_particle_sets,
                                          const RefList<TrialWF>& trial_wf_refs,
                                          const RefList<MCHamiltonian>& hamiltonian_refs,
                                          RngInterface<HighPrecNumber>& rng)
{
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    WorkFloat walker_weight = walker_list[iw].get().BranchWeight;
    if (kpoint_count_ == 0)
    {
      accumulated_weight_ += walker_weight;
      continue;
    }

    std::copy(walker_particle_sets[iw].get().getStructFactor().density_real[0], walker_particle_sets[iw].get().getStructFactor().density_real[0] + kpoint_count_, total_density_re_.begin());
    std::copy(walker_particle_sets[iw].get().getStructFactor().sk_density_imag[0], walker_particle_sets[iw].get().getStructFactor().sk_density_imag[0] + kpoint_count_, total_density_im_.begin());
    for (int i = 1; i < elec_species_count_; ++i)
      add_range_into(walker_particle_sets[iw].get().getStructFactor().density_real[i], walker_particle_sets[iw].get().getStructFactor().density_real[i] + kpoint_count_,
                          total_density_re_.begin());
    for (int i = 1; i < elec_species_count_; ++i)
      add_range_into(walker_particle_sets[iw].get().getStructFactor().sk_density_imag[i], walker_particle_sets[iw].get().getStructFactor().sk_density_imag[i] + kpoint_count_,
                          total_density_im_.begin());

    for (int k = 0; k < kpoint_count_; k++)
    {
      elec_struct_factor_[k] += walker_weight * (total_density_re_[k] * total_density_re_[k] + total_density_im_[k] * total_density_im_[k]);
      elec_density_k_[k] += walker_weight * std::complex<WorkFloat>{total_density_re_[k], total_density_im_[k]};
    }

    accumulated_weight_ += walker_weight;
  }
}

const ParticleSystem& KSpaceCorrelator::findParticleSet(const ParticleSetCatalog& set_pool, const std::string& particle_set_label) const
{
  auto set_lookup(set_pool.find(particle_set_label));
  if (set_lookup == set_pool.end())
  {
    throw UniformAbortError("SpatialSets set pool does not contain \"" + particle_set_label +
                                  "\" so KSpaceCorrelator::get_particleset fails!");
  }
  return *(set_lookup->second.get());
}

void KSpaceCorrelator::declareOperatorDatasets(h5io_store& file)
{
  h5io_group_path h5_group_path{estimator_name_};
  h5io_group_path subgroup_path = h5_group_path / std::string_view("kpoints");
  file.push(subgroup_path, true);
  file.write(ion_set_.getSystemCell().getKVectors().getCartKPoints(), "value");
  file.pop();
}

void KSpaceCorrelator::write(h5io_store& file)
{
  h5io_group_path h5_group_path{estimator_name_};
  file.push(h5_group_path);
  append_struct_factor_offset_ = file.append(elec_struct_factor_, "sfk_e_e", append_struct_factor_offset_);
  append_elec_density_offset_  = file.append(elec_density_k_, "rhok_e", append_elec_density_offset_);
  file.pop();
}

void KSpaceCorrelator::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  int num_cohorts = erased_operator_list.size();
  for (MeasureBase& cohort_est : erased_operator_list)
  {
    auto& cohort_correlator = dynamic_cast<KSpaceCorrelator&>(cohort_est);
    this->elec_struct_factor_ += cohort_correlator.elec_struct_factor_;
    this->elec_density_k_ += cohort_correlator.elec_density_k_;
    accumulated_weight_ += cohort_correlator.accumulated_weight_;
  }
}

void KSpaceCorrelator::serializeToBuffer(PackedBuffer<WorkFloat>& buffer) const
{
  buffer.add(elec_struct_factor_.head_ptr(), elec_struct_factor_.tail_ptr());
  buffer.add(elec_density_k_.head_ptr(), elec_density_k_.tail_ptr());
}

void KSpaceCorrelator::deserializeFromBuffer(PackedBuffer<WorkFloat>& buffer)
{
  buffer.get(elec_struct_factor_.head_ptr(), elec_struct_factor_.tail_ptr());
  buffer.get(elec_density_k_.head_ptr(), elec_density_k_.tail_ptr());
}

void KSpaceCorrelator::beginBlock(int step_count) {}

void KSpaceCorrelator::scaleByWeight(WorkFloat invTotalWeight)
{
  elec_struct_factor_ *= invTotalWeight;
  elec_density_k_ *= invTotalWeight;
  accumulated_weight_ = 0;
}

OwnedPtr<MeasureBase> KSpaceCorrelator::cloneForCohort() const
{
  OwnedPtr<KSpaceCorrelator> cloned_instance(std::make_unique<KSpaceCorrelator>(*this, storage_scope_));
  return cloned_instance;
}

void KSpaceCorrelator::zero()
{
  elec_struct_factor_ = 0;
  elec_density_k_  = 0;
}

}
