
#include "OverlapRefreshTally.h"
#include "TrialWF.h"
#include "MCWaveFunctions/Determinantal/SlaterExpansionBase.h"
#include "MCWaveFunctions/Determinantal/SlaterWfComponent.h"

#include <iostream>
#include <numeric>


namespace simlib
{
OverlapRefreshTally::OverlapRefreshTally(OverlapRefreshTallyInput&& input_src, const TrialWF& wfn, DataScope dl)
    : MeasureBase(dl, input_src.get_name(), std::string{OverlapRefreshTallyInput::type_label}),
      input_settings(std::move(input_src)),
      active_wave_kind(wf_kind_none),
      use_param_gradient(input_settings.xml_section_.get<bool>("param_deriv"))
{
  auto multi_det_refs = wfn.findMultiDetComponents();
  auto single_det_refs  = wfn.findSlaterDetComponents();

  auto nsd  = single_det_refs.size();
  auto num_multi_det = multi_det_refs.size();

  size_t record_width;
  if (num_multi_det == 1 && nsd == 0)
  {
    active_wave_kind                      = multi_det_kind;
    const SlaterExpansionBase& msd = multi_det_refs[0];
    if (!use_param_gradient)
      record_width = msd.getCoeffVector().size();
    else
    {
      throw std::runtime_error("OverlapRefreshTally: use_param_gradient implementation incomplete, needs access to param "
                               "count from wavefunction component myParams");
    }
    if (record_width == 0)
      throw std::runtime_error("OverlapRefreshTally: multidet wavefunction has no parameters.");
  }
  else if (!(num_multi_det == 0 && nsd == 1)) {
    throw std::runtime_error(
        "OverlapRefreshTally requires a single slater or multi-slater determinant component in the trial wavefunction.");
  } else {
    throw std::runtime_error("OverlapRefreshTally: slaterdet wavefunction implementation incomplete");
  }

#ifndef MC_COMPLEX
  const size_t data_size = record_width;
#else
  const size_t data_size = 2 * record_width;
#endif
  storage_.resize(data_size, 0.0);
}


OverlapRefreshTally::OverlapRefreshTally(const OverlapRefreshTally& sh, DataScope dl) : OverlapRefreshTally(sh)
{
  storage_scope_ = dl;
}


void OverlapRefreshTally::accumulate(const RefList<LatticeWalker>& walker_list,
                                    const RefList<ParticleSystem>& walker_particle_sets,
                                    const RefList<TrialWF>& trial_wf_refs,
                                    const RefList<MCHamiltonian>& hamiltonian_refs,
                                    RngInterface<FullReal>& rng)
{
  for (int iw = 0; iw < walker_list.size(); ++iw)
  {
    LatticeWalker& walker      = walker_list[iw];
    ParticleSystem& particle_set      = walker_particle_sets[iw];
    TrialWF& psi = trial_wf_refs[iw];
    WorkFloatType walker_weight        = walker.BranchWeight;
    auto& wcs              = psi.getWaveComponents();

    std::vector<PsiPart*> jastrow_components;
    for (auto& wc : wcs)
      if (!wc->isAntisymmetric())
        jastrow_components.push_back(wc.get());

    if (active_wave_kind == multi_det_kind)
    {
      auto multi_det_refs         = psi.findMultiDetComponents();
      SlaterExpansionBase& msd = multi_det_refs[0];
      if (!use_param_gradient)
        msd.calcIndividualBlockRatios(determinant_ratios);
      else
      {
        throw std::runtime_error("OverlapRefreshTally: use_param_gradient implementation incomplete, needs call to "
                                 "msd.collectOptimizerDerivs with correct myParams");
      }
    }
    else if (active_wave_kind == single_det_rotated)
    {
      throw std::runtime_error("OverlapRefreshTally: slaterdet wavefunction implementation incomplete");
      auto single_det_refs = psi.findSlaterDetComponents();
    }
    else
      throw std::runtime_error("OverlapRefreshTally: impossible branching reached, contact the developers");

    const PsiPart::LogPsiValue jastrow_log =
        std::accumulate(jastrow_components.begin(), jastrow_components.end(), PsiPart::LogPsiValue(0.0),
                        [](const PsiPart::LogPsiValue& sum, const PsiPart* wc) { return sum + wc->get_cached_log(); });
    WorkFloatType jastrow_factor = std::exp(std::real(-2. * jastrow_log));

    accumulated_weight_ += walker_weight;

    assert(determinant_ratios.size() == storage_.size());
    for (int ic = 0; ic < determinant_ratios.size(); ++ic)
    {
#ifndef MC_COMPLEX
      storage_[ic] += walker_weight * jastrow_factor * determinant_ratios[ic];
#else
      auto value = walker_weight * jastrow_factor * std::conj(determinant_ratios[ic]);
      storage_[2 * ic] += std::real(value);
      storage_[2 * ic + 1] += std::imag(value);
#endif
    }
  }
}


void OverlapRefreshTally::declareOperatorDatasets(h5io_store& file)
{
  using namespace std::string_literals;
  std::vector<int> ng(1);
  ng[0] = storage_.size();
  hdf_descriptors_.push_back({{"sh_coeff"}});
  auto& h5o = hdf_descriptors_.back();
  h5o.set_shape(ng, 0);
}


std::unique_ptr<MeasureBase> OverlapRefreshTally::cloneForCohort() const
{
  std::size_t data_size    = storage_.size();
  auto replica_locality = storage_scope_;

  if (storage_scope_ == DataScope::rank)
  {
    replica_locality = DataScope::queue;
    data_size           = 0;
    throw std::runtime_error("There is no memory savings implementation for OverlapRefreshTally");
  }

  auto cloned_instance = std::make_unique<OverlapRefreshTally>(*this, replica_locality);
  cloned_instance->tallyData().resize(data_size);
  return cloned_instance;
}


void OverlapRefreshTally::beginBlock(int step_count) {}


void OverlapRefreshTally::merge_tallies(const RefList<MeasureBase>& erased_operator_list)
{
  if (storage_scope_ == DataScope::cohort)
  {
    MeasureBase::merge_tallies(erased_operator_list);
  }
  else
  {
    throw std::runtime_error("You cannot call merge on a OverlapRefreshTally with this DataScope");
  }
}


}
