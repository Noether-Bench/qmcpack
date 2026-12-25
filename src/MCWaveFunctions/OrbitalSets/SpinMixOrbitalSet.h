
#ifndef SIMLIB_SPINMIXORBITALSET_H
#define SIMLIB_SPINMIXORBITALSET_H

#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include <WorkspaceHandle.h>

namespace simlib
{
class SpinMixOrbitalSet : public ORBITALSet
{
public:
  SpinMixOrbitalSet(const std::string& buffer_label, std::unique_ptr<ORBITALSet>&& up, std::unique_ptr<ORBITALSet>&& dn);
  ~SpinMixOrbitalSet() override;

  bool acceptsRotation() const override { return orbital_up->acceptsRotation() && orbital_down->acceptsRotation(); }
  bool hasOptimizableOrbitals() const override { return orbital_up->hasOptimizableOrbitals() || orbital_down->hasOptimizableOrbitals(); }
  bool supportsIonDerivs() const override { return orbital_up->supportsIonDerivs() || orbital_down->supportsIonDerivs(); }
  std::string classIdentifier() const override { return "SpinMixOrbitalSet"; }
  bool supportsDeviceOffload() const override { return orbital_up->supportsDeviceOffload() || orbital_down->supportsDeviceOffload(); }

  void snapshotParamsForRotation() override;

  void rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy) override;


  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi) override;

  void computeDetRatios(const ProbeParticleSet& VP,
                         OrbitalValues& psi,
                         const OrbitalValues& inverse_line,
                         std::vector<ValueType>& ratio_values) override;

  void batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                            const RefListWithHead<const ProbeParticleSet>& vp_group,
                            const RefList<OrbitalValues>& trial_wf_list,
                            const std::vector<const ValueType*>& inverseRowPtrs,
                            std::vector<std::vector<ValueType>>& ratio_vec_list) const override;

  void evaluateDetSpinMixedRatios(const ProbeParticleSet& VP,
                               OrbitalValues& psi,
                               const std::pair<OrbitalValues, OrbitalValues>& spin_weights,
                               const OrbitalValues& inverse_line,
                               std::vector<ValueType>& ratio_values) override;

  void batch_evaluateDetSpinMixedRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                  const RefListWithHead<const ProbeParticleSet>& vp_group,
                                  const RefList<OrbitalValues>& trial_wf_list,
                                  const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                  const std::vector<const ValueType*>& inverseRowPtrs,
                                  std::vector<std::vector<ValueType>>& ratio_vec_list) const override;

  void evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) override;

  void evaluateVDL_spin(const ParticleSystem& P,
                        int iat,
                        OrbitalValues& psi,
                        OrbitalGradients& grad_psi,
                        OrbitalValues& laplacian_psi,
                        OrbitalValues& spin_deriv) override;

  void batch_evaluateVdlWithSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                              const RefListWithHead<ParticleSystem>& particle_list,
                              int iat,
                              const RefList<OrbitalValues>& value_vec_list,
                              const RefList<OrbitalGradients>& psi_gradient_refs,
                              const RefList<OrbitalValues>& hess_vec_list,
                              StagedMatrix<ComplexNum>& batch_spin_deriv) const override;


  void batch_evaluateVdlAndRatioGradsSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                                              const RefListWithHead<ParticleSystem>& particle_list,
                                              int iat,
                                              const std::vector<const ValueType*>& inverseRowPtrs,
                                              OffloadBatchVDLArray& batch_vdl_arr,
                                              std::vector<ValueType>& ratio_values,
                                              std::vector<SpatialDeriv>& particle_gradient,
                                              std::vector<ValueType>& spin_gradient_out) const override;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) override;

  void batch_evaluate_untransposed(const RefListWithHead<ORBITALSet>& orbital_list,
                               const RefListWithHead<ParticleSystem>& particle_list,
                               int first,
                               int last,
                               const RefList<OrbitalValueTable>& ln_det_list,
                               const RefList<OrbitalGradTable>& grad_ln_det_list,
                               const RefList<OrbitalValueTable>& hess_ln_det_list) const override;

  void evaluate_spin_logdet_untransposed(const ParticleSystem& P,
                                 int first,
                                 int last,
                                 OrbitalValueTable& log_slater_value,
                                 OrbitalGradTable& grad_logdet,
                                 OrbitalValueTable& laplacian_logdet,
                                 OrbitalValueTable& spin_deriv_logdet) override;
  void evaluate_spin_derivative(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalValues& grad_psi) override;

  virtual void evaluateSourceDerivatives(const ParticleSystem& P,
                                  int first,
                                  int last,
                                  const ParticleSystem& emitter,
                                  int source_atom_index,
                                  OrbitalGradTable& orbital_grad_vec) override;

  std::unique_ptr<ORBITALSet> makeReplica() const override;

  void registerResources(WorkspacePool& resource_bundle) const override;

  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override;

  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const override;

  bool ownsBatchResource() const { return bool(batch_scratch_handle_); }

private:
  struct SpinMixOrbitalSetBatchResource;
  WorkspaceHandle<SpinMixOrbitalSetBatchResource> batch_scratch_handle_;

  std::pair<RefListWithHead<ORBITALSet>, RefListWithHead<ORBITALSet>> splitBySpinComponent(
      const RefListWithHead<ORBITALSet>& orbital_list) const;

  void evaluateComponentDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                  const RefListWithHead<const ProbeParticleSet>& vp_group,
                                  const RefList<OrbitalValues>& trial_wf_list,
                                  const std::vector<const ValueType*>& inverseRowPtrs,
                                  std::vector<std::vector<ValueType>>& up_virtual_ratio_lists,
                                  std::vector<std::vector<ValueType>>& down_virtual_ratio_lists) const;

  const std::unique_ptr<ORBITALSet> orbital_up;
  const std::unique_ptr<ORBITALSet> orbital_down;

  OrbitalValues value_scratch_up;
  OrbitalValues value_scratch_down;

  OrbitalGradients grad_scratch_up;
  OrbitalGradients grad_scratch_down;

  OrbitalValues laplacian_scratch_up;
  OrbitalValues laplacian_scratch_down;

  OrbitalValueTable logvalue_scratch_up;
  OrbitalValueTable logvalue_scratch_down;

  OrbitalGradTable loggrad_scratch_up;
  OrbitalGradTable loggrad_scratch_down;

  OrbitalValueTable loglaplacian_scratch_up;
  OrbitalValueTable loglaplacian_scratch_down;
};

}
#endif
