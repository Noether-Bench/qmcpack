

#include "ParamObjectiveCohortData.h"
#include "MCWaveFunctions/TrialWF.h"

namespace simlib
{
ParamObjectiveCohortData::ParamObjectiveCohortData(int cohort_size,
                                             ParticleSystem& P,
                                             TrialWF& Psi,
                                             MCHamiltonian& H,
                                             RngInterface<FullReal>& Rng)
    : hkin_res_("h0 resource"), e0_(0.0), e2_(0.0), weight_acc_(0.0)
{
  P.registerResources(walker_resource_set_.particle_shared);
  Psi.registerResources(walker_resource_set_.trial_wf_shared);
  H.registerResources(walker_resource_set_.hamiltonian_shared);

  logpsi_frozen_.resize(cohort_size);
  logpsi_tunable_.resize(cohort_size);

  wfn_ptr_list_.resize(cohort_size);
  particle_ptr_list_.resize(cohort_size);
  ham_ptr_list_.resize(cohort_size);
  hkin_ptr_list_.resize(cohort_size);

  rng_clone_list_.resize(cohort_size);

  const auto wf_dependent_operators = H.gatherTrialWFDependentOps();
  MCHamiltonian H_FREE_PART("h_free");
  for (HamiltonianTerm& axis_coord : wf_dependent_operators)
    H_FREE_PART.insertOperator(axis_coord.makeReplica(P, Psi), axis_coord.displayName());
  H_FREE_PART.registerResources(hkin_res_);

  for (int ib = 0; ib < cohort_size; ib++)
  {
    particle_ptr_list_[ib] = std::make_unique<ParticleSystem>(P);
    auto& particleCopy     = *particle_ptr_list_[ib];

    wfn_ptr_list_[ib] = Psi.makeReplica(particleCopy);
    auto& wfnCopy    = *wfn_ptr_list_[ib];

    ham_ptr_list_[ib]  = H.makeReplica(particleCopy, wfnCopy);
    hkin_ptr_list_[ib] = H_FREE_PART.makeReplica(particleCopy, wfnCopy);

    rng_clone_list_[ib] = Rng.makeReplica();
    ham_ptr_list_[ib]->attachRandomSource(rng_clone_list_[ib].get());
    hkin_ptr_list_[ib]->attachRandomSource(rng_clone_list_[ib].get());
  }
  rng_backup_ptr_ = Rng.makeReplica();
}

void ParamObjectiveCohortData::reset_log_psi()
{
  std::fill(logpsi_tunable_.begin(), logpsi_tunable_.end(), 0.0);
  std::fill(logpsi_frozen_.begin(), logpsi_frozen_.end(), 0.0);
}

RefList<ParticleSystem> ParamObjectiveCohortData::get_particle_list(int len)
{
  return ownedAsRefListSubset(particle_ptr_list_, 0, len);
}

RefList<TrialWF> ParamObjectiveCohortData::get_wfn_list(int len)
{
  return ownedAsRefListSubset(wfn_ptr_list_, 0, len);
}

RefList<MCHamiltonian> ParamObjectiveCohortData::get_ham_list(int len)
{
  return ownedAsRefListSubset(ham_ptr_list_, 0, len);
}

RefList<MCHamiltonian> ParamObjectiveCohortData::get_hkin_list(int len)
{
  return ownedAsRefListSubset(hkin_ptr_list_, 0, len);
}

}
