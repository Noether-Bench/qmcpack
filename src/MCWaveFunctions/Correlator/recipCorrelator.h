

#ifndef SIMLIB_RECIPCORRELATOR_H
#define SIMLIB_RECIPCORRELATOR_H

#include <array>
#include <complex>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "CoreData/xml_helpers.h"
#include "MCWaveFunctions/PsiPart.h"

namespace simlib
{
class recipCorrelator : public PsiPart
{
public:
  enum SymmetryMode
  {
    LATTICE_SYMMETRY,
    SPHERICAL_SYMM,
    UNSYMMETRIZED
  };

private:
  using ComplexNum     = std::complex<WorkFloatType>;
  using HighPrecPos     = FixedVector<FullReal, CORE_DIM>;
  using HighPrecComplex = std::complex<FullReal>;
  using RecipIndex          = FixedVector<int, CORE_DIM>;

  struct RecipVecSet
  {
    std::vector<PointVec> GVectorList;
    std::vector<RecipIndex> recip_indices;
    RecipIndex axis_limits{0};
    std::vector<std::pair<int, int>> symmetry_groups;
  };

  template<typename T>
  class TunableWeights : public TunableObject
  {
  public:
    TunableWeights(const std::string& id, const RecipVecSet& recip_set);
    TunableWeights(const TunableWeights& old, const RecipVecSet& recip_set);

    void registerVariablesExclusive(TunableParamSet& active) final
    {
      myParams.setSlotsIdentity();
      active.mergeFrom(myParams);
    }
    void syncVariableIndices(const TunableParamSet& active) { myParams.resolveSlot(active); }
    void applyParamValuesExclusive(const TunableParamSet& active) final;

    void assignWeights(const std::vector<WorkFloatType>& param_vec, const char* label);
    bool anyVarActive() const;
    int activeSlot(int local_slot) const { return myParams.mirror_sign(local_slot); }
    const std::vector<T>& param_vec() const { return unpacked_weights_; }

  private:
    void broadcastGroupWeights();

    const std::vector<std::pair<int, int>>& symmetry_groups_;
    std::vector<T> symmetry_weights_;
    std::vector<T> unpacked_weights_;
  };

  const ParticleSystem& ion_set_;
  const WorkFloatType inv_volume_;
  const RecipVecSet one_body_recip_set_;
  const RecipVecSet two_body_recip_set_;
  const std::vector<int> one_body_variable_index_map_;
  const std::vector<int> two_body_variable_index_map_;

  TunableWeights<ComplexNum> one_body_tunable_;
  TunableWeights<WorkFloatType> two_body_tunable_;

  std::vector<ComplexNum> two_body_struct_factor_;
  std::vector<WorkFloatType> one_body_per_elec_;

  std::array<std::vector<WorkFloatType>, CORE_DIM> angle_1d_;
  std::array<std::vector<ComplexNum>, CORE_DIM> phasor_1d_;
  std::vector<ComplexNum> one_body_recip_phasors_;
  std::vector<ComplexNum> two_body_recip_phasors_new_;
  std::vector<ComplexNum> two_body_recip_phasors_old_;

  WorkFloatType queued_log_ratio_ = 0;
  WorkFloatType queued_one_body_val_new_ = 0;

  static RecipVecSet buildRecipSet(const ParticleSystem& ion_pset_ptr, WorkFloatType kspace_cutoff, SymmetryMode k_symmetry_kind, bool use_struct_factor);

  static std::vector<int> buildVariableIndexMap(const RecipVecSet& recip_set, int stride);

  static void computeStructFactor(const ParticleSystem& ion_pset_ptr,
                              int ion_species_count,
                              const HighPrecPos& recip_vec,
                              std::vector<HighPrecComplex>& species_struct_factor);

  void resizeAngleTables();

  void fillRecipPhasors(const PointVec& r, const RecipVecSet& recip_set, std::vector<ComplexNum>& recipPhasors);

  recipCorrelator(const recipCorrelator& old);

public:
  /// which k-vector shells a term keeps
  struct ShellSelection
  {
    SymmetryMode sym_mode;
    WorkFloatType k_cut;
  };

  /// k-space settings of the one-body or the two-body term
  struct TermSettings
  {
    std::string tag;
    ShellSelection shells;
    bool spin_resolved;
  };

  recipCorrelator(const ParticleSystem& ion_pset_ptr,
                ParticleSystem& electron_particle_set,
                const TermSettings& one_body,
                const TermSettings& two_body);

  void assignWeights(std::vector<WorkFloatType>& one_body_weights, std::vector<WorkFloatType>& two_body_weights);

  std::string classIdentifier() const override { return "recipCorrelator"; }
  bool hasOptimizableOrbitals() const override { return true; }
  void syncVariableIndices(const TunableParamSet& active) override;
  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override;

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override;

  LogPsiValue computeLogGradLap(const ParticleSystem& P,
                      ParticleSystem::ParticleDerivVec& G,
                      ParticleSystem::ParticleSecondDeriv& L,
                      bool fullrecompute = false) override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;
  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override;
  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override;

  void revertMove(int iat) override;
  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;
  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override;
  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override;

  bool put(xmlNodePtr cur);
  void dumpOneBodyTable(std::ostream& os);
  void dumpTwoBodyTable(std::ostream& os);

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const override;

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& active,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op) override;

  void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& active, Vector<ValueType>& logpsi_param_derivs) override;

  void computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values) override;
  void computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values) override;
};
}
#endif
