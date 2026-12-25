

#ifndef SIMLIB_TRIALWF_DERIV_EVALUATOR_H
#define SIMLIB_TRIALWF_DERIV_EVALUATOR_H

#include "MCWaveFunctions/PsiPart.h"
#include "WorkspacePool.h"
#include "MiscTools/WorkspacePool.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "ConfigDefs.h"
#include "SpatialSets/ParticleSystem.h"

namespace simlib
{
class SlaterExpansionBase;

class TrialWFDerivEvaluator
{
public:
  using OrbitalValueTable = ORBITALSet::OrbitalValueTable;
  using OrbitalGradTable  = ORBITALSet::OrbitalGradTable;
  using SecondDerivMatrix  = ORBITALSet::SecondDerivMatrix;
  using IndexInteger   = MCTraits::IndexInteger;
  using WorkFloatType    = MCTraits::WorkFloatType;
  using ValueType   = MCTraits::ValueType;
  using SpatialDeriv    = MCTraits::SpatialDeriv;
  using OrbitalValues = ORBITALSet::OrbitalValues;
  using OrbitalGradients  = ORBITALSet::OrbitalGradients;

  TrialWFDerivEvaluator() = default;
  void registerOrbitalGroup(const ParticleSystem& P, const IndexInteger group_slot, ORBITALSet* spo);
  inline void appendJastrow(PsiPart* j) { jastrow_comps_.push_back(j); };

  void attachSlaterExpansion(const ParticleSystem& P, const SlaterExpansionBase* msd);
  inline bool usesMultiDetExpansion() const { return slater_expansion_; }
  inline const SlaterExpansionBase& getSlaterExpansion() const
  {
    if (!slater_expansion_)
    {
      throw std::runtime_error("Error: No MultiSlaterDet registered for this TrialWFDerivEvaluator");
    }
    return *slater_expansion_;
  }


  IndexInteger getTrialWFGroupIndex(const IndexInteger gid) const;

  inline IndexInteger orbitalSetTotal() const { return orbital_sets_.size(); };
  ORBITALSet* getOrbitalSetByName(const IndexInteger sid) const { return orbital_sets_[sid]; };
  inline IndexInteger setOrbitalTotal(const IndexInteger sid) const { return orbital_sets_[sid]->size(); };


  void fillValueMats(const ParticleSystem& P, std::vector<OrbitalValueTable>& value_mats_out) const;

  IndexInteger fillElectronRow(const ParticleSystem& P, const IndexInteger iel, OrbitalValues& val) const;

  void collectGradLaplMats(const ParticleSystem& P,
                      std::vector<OrbitalValueTable>& value_mats,
                      std::vector<OrbitalGradTable>& grad_mats,
                      std::vector<OrbitalValueTable>& lapl_mats) const;

  void getIonDerivMats(const ParticleSystem& P,
                   const ParticleSystem& emitter,
                   const int iat,
                   std::vector<std::vector<OrbitalValueTable>>& deriv_mats) const;

  void getStrainDerivMats(const ParticleSystem& P, const int mu, const int nu, std::vector<OrbitalValueTable>& deriv_mats) const;


  void getStrainDerivMats(const ParticleSystem& P,
                      const int mu,
                      const int nu,
                      std::vector<OrbitalValueTable>& deriv_mats,
                      std::vector<OrbitalGradTable>& strain_grad_mats,
                      std::vector<OrbitalValueTable>& deriv_lapl_mats) const;

  void getStrainDerivMatsAll(const ParticleSystem& P,
                         std::vector<ORBITALSet::StrainScalarMatrices>& deriv_mats,
                         std::vector<ORBITALSet::StrainGradientMatrices>& strain_grad_mats,
                         std::vector<ORBITALSet::StrainScalarMatrices>& deriv_lapl_mats) const;
  void getStrainJastrowDeriv(const ParticleSystem& P,
                      const int mu,
                      const int nu,
                      ValueType& deriv_value,
                      ParticleSystem::ParticleDerivVec& dG,
                      ParticleSystem::ParticleSecondDeriv& dL) const;

  void getIonDerivGradLapl(const ParticleSystem& P,
                               const ParticleSystem& emitter,
                               int iat,
                               std::vector<std::vector<OrbitalValueTable>>& deriv_mats,
                               std::vector<std::vector<OrbitalGradTable>>& strain_grad_mats,
                               std::vector<std::vector<OrbitalValueTable>>& deriv_lapl_mats) const;


  WorkFloatType computeJastrowVdl(const ParticleSystem& P,
                              ParticleSystem::ParticleDerivVec& G,
                              ParticleSystem::ParticleSecondDeriv& L) const;

  WorkFloatType computeJastrowRatio(ParticleSystem& P, const int iel) const;

  WorkFloatType evalJastrowRatioAndGrad(ParticleSystem& P, const int iel, SpatialDeriv& per_ion_gradient) const;

  void computeJastrowStrainRatios(const ProbeParticleSet& VP,
                                        const int mu,
                                        const int nu,
                                        std::vector<ValueType>& ratio_values,
                                        std::vector<ValueType>& deriv_ratios) const;

  void computeJastrowStrainRatiosAll(const ProbeParticleSet& VP,
                                           std::vector<ValueType>& ratio_values,
                                           std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios) const;
  SpatialDeriv computeJastrowSourceGrad(ParticleSystem& P, ParticleSystem& emitter, const int iat) const;

  SpatialDeriv computeJastrowSourceGrad(ParticleSystem& P,
                                     ParticleSystem& emitter,
                                     const int iat,
                                     FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
                                     FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim) const;

  void extractSpeciesBlocks(const std::vector<OrbitalValueTable>& A, std::vector<OrbitalValueTable>& SpeciesSlices) const;

  ValueType computeSpeciesDerivative(const std::vector<OrbitalValueTable>& InverseMat,
                                const std::vector<OrbitalValueTable>& X,
                                const std::vector<OrbitalValueTable>& dM,
                                const std::vector<OrbitalValueTable>& dB) const;

  struct DetExcitationView
  {
    int leading_slot         = 0;
    int num_determinants            = 0;
    int particles_per_walker           = 0;
    int orbitals_in_det        = 0;
    int excitation_depth       = 0;
    const int* det_records     = nullptr;
    std::vector<int> ndets_per_excit_level;
    std::vector<ValueType> ref_ratios;

    template<typename MDD>
    static DetExcitationView from(const MDD& det)
    {
      DetExcitationView v;
      v.leading_slot   = det.getFirstElecIndex();
      v.num_determinants      = det.getDetCount();
      v.particles_per_walker     = det.getParticleCount();
      v.orbitals_in_det  = det.getOrbitalTotal();
      v.excitation_depth = det.getMaxExcitLevel();
      v.det_records      = det.getDetRecords().data();
      v.ndets_per_excit_level.resize(v.excitation_depth + 1);
      for (int k = 0; k <= v.excitation_depth; ++k)
        v.ndets_per_excit_level[k] = det.getNdetPerExcitLevel(k);
      const auto& ratio_values = det.getRefRatios();
      v.ref_ratios.resize(ratio_values.size());
      for (size_t i = 0; i < ratio_values.size(); ++i)
        v.ref_ratios[i] = static_cast<ValueType>(ratio_values[i]);
      return v;
    }
  };

  std::vector<DetExcitationView> getSpinBlockViews(const ParticleSystem& P, std::vector<IndexInteger>& multi_det_orbital_ids) const;

  /// the four per-group matrices used by computeExcitationDerivs_dparam
  struct InverseProducts
  {
    const std::vector<OrbitalValueTable>& m;
    const std::vector<OrbitalValueTable>& b;
    const std::vector<OrbitalValueTable>& dm;
    const std::vector<OrbitalValueTable>& db;
  };

  void computeExcitationDerivs_dparam(const InverseProducts& inv_products,
                                const std::vector<IndexInteger>& multi_det_orbital_ids,
                                const std::vector<DetExcitationView>& det_views,
                                std::vector<OrbitalValues>& dvals_dparam_obs,
                                std::vector<OrbitalValues>& dvals_dparam) const;

  void computeExcitationDerivs_obs(const std::vector<OrbitalValueTable>& inv_times_m,
                                const std::vector<OrbitalValueTable>& inv_times_b,
                                const std::vector<IndexInteger>& multi_det_orbital_ids,
                                const std::vector<DetExcitationView>& det_views,
                                std::vector<OrbitalValues>& dvals_obs) const;

  std::tuple<TrialWFDerivEvaluator::ValueType, TrialWFDerivEvaluator::ValueType, TrialWFDerivEvaluator::ValueType>
      computeMultiDetDerivativeTotals(const std::vector<DetExcitationView>& det_views,
                                 const std::vector<OrbitalValues>& dvals_dparam_obs,
                                 const std::vector<OrbitalValues>& dvals_obs,
                                 const std::vector<OrbitalValues>& dvals_dparam) const;


  void invertSpeciesBlocks(const std::vector<OrbitalValueTable>& M, std::vector<OrbitalValueTable>& InverseMat);

  void computeBlockProducts(const std::vector<OrbitalValueTable>& InverseMat, const std::vector<OrbitalValueTable>& B, std::vector<OrbitalValueTable>& X);

  void assembleIntermediates(const std::vector<OrbitalValueTable>& InverseMat,
                          const std::vector<OrbitalValueTable>& B,
                          const std::vector<OrbitalValueTable>& M,
                          std::vector<OrbitalValueTable>& X,
                          std::vector<OrbitalValueTable>& inv_times_b,
                          std::vector<OrbitalValueTable>& inv_times_m);

  void assembleIntermediates_dparam(const std::vector<OrbitalValueTable>& InverseMat,
                              const std::vector<std::vector<OrbitalValueTable>>& dB,
                              const std::vector<std::vector<OrbitalValueTable>>& dM,
                              std::vector<std::vector<OrbitalValueTable>>& inv_times_db,
                              std::vector<std::vector<OrbitalValueTable>>& inv_times_dm);

  void zeroMatrices(std::vector<OrbitalValueTable>& A);

  void zeroVectors(std::vector<OrbitalValues>& A);

  ValueType traceProductSum(const std::vector<OrbitalValueTable>& A, const std::vector<OrbitalValueTable>& B);

  void applyBlockTransform(const OrbitalValueTable& A, const OrbitalValueTable& B, OrbitalValueTable& X) const;

  static void registerResources(WorkspacePool& resource_bundle);

  static void borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<TrialWFDerivEvaluator>& wrapper_group);

  static void returnResource(WorkspacePool&, const RefListWithHead<TrialWFDerivEvaluator>& wrapper_group);


private:
  std::vector<ORBITALSet*> orbital_sets_;
  std::vector<IndexInteger> group_ids_;
  std::vector<OrbitalValueTable> psi_mats_;
  std::vector<OrbitalValueTable> psi_inv_mats_;
  std::vector<PsiPart*> jastrow_comps_;
  const SlaterExpansionBase* slater_expansion_ = nullptr;

  struct TrialWFDerivEvaluatorMultiWalkerMem;
  WorkspaceHandle<TrialWFDerivEvaluatorMultiWalkerMem> batch_mem_handle_;
};

}
#endif
