

#ifndef SIMLIB_SLATER_DETERMINANT_BASE_H
#define SIMLIB_SLATER_DETERMINANT_BASE_H

#include <stdexcept>
#include "MCWaveFunctions/PsiPart.h"
#include "MCWaveFunctions/OrbitalSets/ORBITALSet.h"
#include "MiscTools/TimerRegistry.h"
#include "CPU/math.hpp"

namespace simlib
{
enum class InverterKind
{
  HOST_CPU,
  ON_DEVICE,
};

class SlaterDeterminantBase : public PsiPart
{
public:
  SlaterDeterminantBase(const std::string& impl_type_name, ORBITALSet& phi, int first, int last)
      : MatUpdateTimer(allocGlobalTimer(impl_type_name + "::update", timer_level_detailed)),
        SingleRatioTimer(allocGlobalTimer(impl_type_name + "::ratio", timer_level_detailed)),
        InvertTimer(allocGlobalTimer(impl_type_name + "::invert_tensor", timer_level_detailed)),
        PackTimer(allocGlobalTimer(impl_type_name + "::buffer", timer_level_detailed)),
        OrbitalValueTimer(allocGlobalTimer(impl_type_name + "::spoval", timer_level_detailed)),
        OrbitalVDLTimer(allocGlobalTimer(impl_type_name + "::spovgl", timer_level_detailed)),
        orbital_set_(phi),
        StartSlot(first),
        EndSlot(last),
        OrbitalTotal(last - first),
        ParticleCount(last - first)
  {}

  ~SlaterDeterminantBase() override {}

  SlaterDeterminantBase(const SlaterDeterminantBase& s)            = delete;
  SlaterDeterminantBase& operator=(const SlaterDeterminantBase& s) = delete;

  inline ORBITALSet& getOrbitalSetRef() { return orbital_set_; }

  inline int getFirstElecIndex() const { return StartSlot; }
  inline int getOrbitalLast() const { return EndSlot; }

#ifndef NDEBUG
  virtual OrbitalValueTable& getSlaterInverse() { return placeholder_mat; }
#endif

  virtual void registerTrialWFFastDerivWrapper(const ParticleSystem& P, TrialWFDerivEvaluator& twf) const override
  { throw std::runtime_error("SlaterDeterminantBase::registerTrialWFFastDerivWrapper must be overridden\n"); }

  bool isAntisymmetric() const final { return true; }

  inline bool hasOptimizableOrbitals() const final { return orbital_set_.hasOptimizableOrbitals(); }

  virtual void collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs) override
  {
  }

  using PsiPart::collectOptimizerDerivs;
  using PsiPart::computeLogGradLap;
  using PsiPart::computeLogValue;
  using PsiPart::batch_computeLogGradLap;
  using PsiPart::batch_computeLogValue;
  using PsiPart::rebuild_state;

  using PsiPart::readStateFromBuffer;
  using PsiPart::declareWalkerFields;
  using PsiPart::packToBuffer;

  using PsiPart::borrowResource;
  using PsiPart::registerResources;
  using PsiPart::returnResource;

  using PsiPart::commitMove;
  using PsiPart::finishUpdates;
  using PsiPart::computeGradient;
  using PsiPart::batch_commitOrRevertMove;
  using PsiPart::batch_calcRatio;
  using PsiPart::batch_finishUpdates;
  using PsiPart::batch_computeGradient;
  using PsiPart::batch_setupGroup;
  using PsiPart::batch_ratioAndGrad;
  using PsiPart::ratio;
  using PsiPart::ratioAndGrad;
  using PsiPart::revertMove;

  using PsiPart::computeSourceGradient;
  using PsiPart::computeHessian;
  using PsiPart::computeRatios;
  using PsiPart::computeRatiosAllToOne;
  using PsiPart::computeSpinorRatios;
  using PsiPart::batch_computeRatios;

  [[noreturn]] std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const final
  {
    throw std::runtime_error(" Illegal action. Cannot use SlaterDeterminantBase::makeReplica");
  }

  [[noreturn]] void batch_setupGroup(const RefListWithHead<PsiPart>& component_ref_list,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    int ig) const override
  {
    throw std::runtime_error(" Illegal action. Cannot use SlaterDeterminantBase::batch_setupGroup with particle_sets and ig.");
  }

  inline virtual void batch_computeSpinorRatios(
      const RefListWithHead<PsiPart>& component_ref_list,
      const RefListWithHead<const ProbeParticleSet>& vp_group,
      const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
      std::vector<std::vector<ValueType>>& ratio_values) const override
  { batch_evalSpinorRatios_serialLoop(component_ref_list, vp_group, spin_factor_pair_list, ratio_values); }

  [[noreturn]] WaveAmplitude ratioAndGradWithSpin(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient, ComplexNum& spin_derivative) override
  {
    throw std::runtime_error("  SlaterDeterminantBase::ratioAndGradWithSpin():  Implementation required\n");
  }

  [[noreturn]] SpatialDeriv computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative) override
  {
    throw std::runtime_error("  SlaterDeterminantBase::computeGradientWithSpin():  Implementation required\n");
  }

  [[noreturn]] virtual void collectOptimizerDerivs(ParticleSystem& P,
                                                const TunableParamSet& active,
                                                int offset,
                                                Table2D<WorkFloatType>& logpsi_param_derivs,
                                                NdArray<SpatialDeriv, 3>& dG,
                                                Table2D<WorkFloatType>& dL)
  {
    throw std::runtime_error(" Illegal action. Cannot use SlaterDeterminantBase::collectOptimizerDerivs");
  }
  virtual std::unique_ptr<SlaterDeterminantBase> copyStateFrom(ORBITALSet& phi) const = 0;

protected:
  WallTimer &MatUpdateTimer, &SingleRatioTimer, &InvertTimer, &PackTimer, &OrbitalValueTimer, &OrbitalVDLTimer;
  ORBITALSet& orbital_set_;
  const int StartSlot;
  const int EndSlot;
  const int OrbitalTotal;
  const int ParticleCount;

#ifndef NDEBUG
  OrbitalValueTable placeholder_mat;
#endif
};

}
#endif
