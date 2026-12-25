

#ifndef SIMLIB_PARAMOBJECTIVECOHORTDATA_H
#define SIMLIB_PARAMOBJECTIVECOHORTDATA_H

#include "MCDrivers/WaveFnTuning/ParamObjective.h"
#include "Population/WalkerResources.h"

namespace simlib
{


class ParamObjectiveCohortData
{
public:
  using ResultReal = simlib::MCTraits::WorkFloatType;
  using FullReal = MCTraits::FullReal;
  ParamObjectiveCohortData(int cohort_size,
                        ParticleSystem& P,
                        TrialWF& Psi,
                        MCHamiltonian& H,
                        RngInterface<FullReal>& Rng);

  void reset_log_psi();

  RefList<ParticleSystem> get_particle_list(int len);
  RefList<TrialWF> get_wfn_list(int len);
  RefList<MCHamiltonian> get_ham_list(int len);
  RefList<MCHamiltonian> get_hkin_list(int len);

  std::vector<ResultReal>& get_log_psi_baseline() { return logpsi_frozen_; }
  std::vector<ResultReal>& get_log_psi_optimized() { return logpsi_tunable_; }

  OwnedPtrList<RngInterface<FullReal>>& get_random_gen_ptrs() { return rng_clone_list_; }
  RngInterface<FullReal>& get_saved_random_gen() { return *rng_backup_ptr_; }



  ResultReal& get_energy_sum() { return e0_; }
  ResultReal& get_energy_sq_sum() { return e2_; }

  ResultReal& get_weight_sum() { return weight_acc_; }

  WalkerResourceSet& sharedResourceSet() { return walker_resource_set_; }
  WorkspacePool& get_ref_ham_res() { return hkin_res_; }

private:
  std::vector<ResultReal> logpsi_frozen_;
  std::vector<ResultReal> logpsi_tunable_;

  OwnedPtrList<TrialWF> wfn_ptr_list_;
  OwnedPtrList<ParticleSystem> particle_ptr_list_;
  OwnedPtrList<MCHamiltonian> ham_ptr_list_;
  OwnedPtrList<MCHamiltonian> hkin_ptr_list_;
  OwnedPtrList<RngInterface<FullReal>> rng_clone_list_;

  WalkerResourceSet walker_resource_set_;

  WorkspacePool hkin_res_;

  std::unique_ptr<RngInterface<FullReal>> rng_backup_ptr_;

  ResultReal e0_;
  ResultReal e2_;

  ResultReal weight_acc_;
};


}
#endif
