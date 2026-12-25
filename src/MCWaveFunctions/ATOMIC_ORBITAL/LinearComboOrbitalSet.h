

#ifndef SIMLIB_BASIS_COEF_SET_H
#define SIMLIB_BASIS_COEF_SET_H

#include <memory>
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MCWaveFunctions/AoBasisBase.h"

#include "MathKernels/DenseMatOps.h"
#include "MathKernels/InvDetKernels.h"

namespace simlib
{
struct LinearComboOrbitalSet : public ORBITALSet
{
public:
  using localized_set_type         = SoaAoBasisBase<ValueType>;
  using vdl_type           = localized_set_type::vdl_type;
  using vdh_type           = localized_set_type::vdh_type;
  using vdhdh_type         = localized_set_type::vdhdh_type;
  using DeviceValueMatrix = StagedMatrix<ValueType>;

  std::unique_ptr<localized_set_type> basisPtr;
  std::shared_ptr<DeviceValueMatrix> C;

  LinearComboOrbitalSet(const std::string& buffer_label,
                std::unique_ptr<localized_set_type>&& bs,
                size_t orbitals_in_set,
                bool identity,
                bool offload_enabled);

  LinearComboOrbitalSet(const LinearComboOrbitalSet& in);

  bool acceptsRotation() const final { return true; }

  bool supportsIonDerivs() const final { return true; }

  bool supportsDeviceOffload() const override { return offloadEnabled_; }

  std::string classIdentifier() const final { return "LinearComboOrbitalSet"; }

  std::unique_ptr<ORBITALSet> makeReplica() const final;

  void snapshotParamsForRotation() final { Coef_backup = std::make_shared<DeviceValueMatrix>(*C); }

  void rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy) final;


  int getBasisCount() const { return (!((basisPtr == nullptr)) ? (basisPtr->getBasisCount()) : (0)); }

  bool isCoeffIdentity() const { return BasisIsOrbitals; };

  void validateState() const final;

  void finishConstruction() override;

  void evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi) final;

  void evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) final;

  void batch_evaluateValue(const RefListWithHead<ORBITALSet>& orbital_list,
                        const RefListWithHead<ParticleSystem>& particle_list,
                        int iat,
                        const RefList<OrbitalValues>& value_vec_list) const final;

  void batch_evaluateVDL(const RefListWithHead<ORBITALSet>& orbital_list,
                      const RefListWithHead<ParticleSystem>& particle_list,
                      int iat,
                      const RefList<OrbitalValues>& value_vec_list,
                      const RefList<OrbitalGradients>& psi_gradient_refs,
                      const RefList<OrbitalValues>& hess_vec_list) const final;

  void batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                            const RefListWithHead<const ProbeParticleSet>& vp_group,
                            const RefList<OrbitalValues>& trial_wf_list,
                            const std::vector<const ValueType*>& inverseRowPtrs,
                            std::vector<std::vector<ValueType>>& ratio_vec_list) const final;

  void computeDetRatios(const ProbeParticleSet& VP,
                         OrbitalValues& psi,
                         const OrbitalValues& inverse_vec,
                         std::vector<ValueType>& ratio_values) final;

  void batch_evaluateVDLandDetRatioGrads(const RefListWithHead<ORBITALSet>& orbital_list,
                                      const RefListWithHead<ParticleSystem>& particle_list,
                                      int iat,
                                      const std::vector<const ValueType*>& inverseRowPtrs,
                                      OffloadBatchVDLArray& batch_vdl_arr,
                                      std::vector<ValueType>& ratio_values,
                                      std::vector<SpatialDeriv>& particle_gradient) const final;

  void evaluateVDH(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, SecondDerivVector& hessians_out) final;

  void evaluateVDHDH(const ParticleSystem& P,
                     int iat,
                     OrbitalValues& psi,
                     OrbitalGradients& grad_psi,
                     SecondDerivVector& hessians_out,
                     TripleDerivVector& third_derivs) final;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            OrbitalValueTable& laplacian_logdet) final;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& hess_logdet) final;

  void evaluate_by_particle(const ParticleSystem& P,
                            int first,
                            int last,
                            OrbitalValueTable& log_slater_value,
                            OrbitalGradTable& grad_logdet,
                            SecondDerivMatrix& hess_logdet,
                            TripleDerivMatrix& third_logdet) final;


  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& src_grads) final;

  void evaluateSourceDerivatives(const ParticleSystem& P,
                          int first,
                          int last,
                          const ParticleSystem& emitter,
                          int source_atom_index,
                          OrbitalGradTable& src_grads,
                          SecondDerivMatrix& src_hessians,
                          OrbitalGradTable& src_lapl_grads) final;

  void computeGradSourceRow(const ParticleSystem& P,
                             int iel,
                             const ParticleSystem& emitter,
                             int source_atom_index,
                             OrbitalGradients& src_grads) final;

  void registerResources(WorkspacePool& resource_bundle) const final;
  void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const final;
  void returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const final;

protected:
  const IndexInteger AoBasisSize;
  std::shared_ptr<DeviceValueMatrix> Coef_backup;
  const bool BasisIsOrbitals;
  const bool offloadEnabled_;

  vdl_type WorkBuf;
  vdl_type WorkOrbVdl;

  vdh_type WorkBasVdh;
  vdh_type WorkOrbVdh;

  vdhdh_type WorkBasVdhdh;
  vdhdh_type WorkOrbVdhdh;

private:
  void evaluate_vdl_impl(const vdl_type& workspace_buf, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi) const;

  void evaluate_vdl_impl(const vdl_type& workspace_buf,
                         int i,
                         OrbitalValueTable& log_slater_value,
                         OrbitalGradTable& grad_logdet,
                         OrbitalValueTable& laplacian_logdet) const;


  void evaluate_vdh_impl(const vdh_type& workspace_buf, OrbitalValues& psi, OrbitalGradients& grad_psi, SecondDerivVector& laplacian_psi) const;

  void evaluate_vdh_impl(const vdh_type& workspace_buf,
                         int i,
                         OrbitalValueTable& log_slater_value,
                         OrbitalGradTable& grad_logdet,
                         SecondDerivMatrix& logdet_ion_hess_vdh) const;
  void evaluate_vdhdh_impl(const vdhdh_type& workspace_buf,
                           OrbitalValues& psi,
                           OrbitalGradients& grad_psi,
                           SecondDerivVector& laplacian_psi,
                           TripleDerivVector& grad_of_hessian) const;

  void evaluate_vdhdh_impl(const vdhdh_type& workspace_buf,
                           int i,
                           OrbitalValueTable& log_slater_value,
                           OrbitalGradTable& grad_logdet,
                           SecondDerivMatrix& logdet_ion_hess_vdh,
                           TripleDerivMatrix& logdet_ion_third) const;


  void fill_ion_grad_impl(const vdl_type& workspace_buf, int i, OrbitalGradTable& grad_logdet) const;

  void fill_ion_derivs_vdl_impl(const vdhdh_type& workspace_buf,
                                  int i,
                                  OrbitalGradTable& grad_logdet,
                                  SecondDerivMatrix& logdet_ion_hess_vdl,
                                  OrbitalGradTable& logdet_ion_grad_lap) const;

  void fill_ion_grad_row_impl(const vdl_type& workspace_buf, OrbitalGradients& grad_logdet) const;

  void batch_evaluateVDLImplGEMM(const RefListWithHead<ORBITALSet>& orbital_list,
                              const RefListWithHead<ParticleSystem>& particle_list,
                              int iat,
                              OffloadBatchVDLArray& batch_vdl_arr) const;

  void batch_evaluateValueImplGEMM(const RefListWithHead<ORBITALSet>& orbital_list,
                                const RefListWithHead<ParticleSystem>& particle_list,
                                int iat,
                                OffloadBatchVArray& phi_v) const;

  void batch_evaluateValueVPsImplGEMM(const RefListWithHead<ORBITALSet>& orbital_list,
                                   const RefListWithHead<const ProbeParticleSet>& vp_group,
                                   OffloadBatchVArray& phi_v) const;

  RefListWithHead<localized_set_type> gatherBasisRefs(const RefListWithHead<ORBITALSet>& orbital_list) const;

  struct OrbitalBatchResource;
  WorkspaceHandle<OrbitalBatchResource> batch_mem_handle_;
  WallTimer& basis_eval_timer_;
  WallTimer& combine_timer_;
};
}
#endif
