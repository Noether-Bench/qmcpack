

#ifndef SIMLIB_ELECTRON_GAS_JASTROW_H
#define SIMLIB_ELECTRON_GAS_JASTROW_H

#include "MCWaveFunctions/PsiPart.h"
#include "FarField/PeriodicHandlerBase.h"
#include "MCWaveFunctions/Correlator/CubicSplineFunctor.h"
#include "MCWaveFunctions/Correlator/ResampledSplineFunctors.h"
#include "MCWaveFunctions/Correlator/LongRangePartitionUtilities.h"
#include "MCWaveFunctions/Correlator/recipCorrelator.h"

namespace simlib
{
class ElectronGasJastrow : public PsiPart
{
  using PartitionHandlerType = PeriodicHandlerBase;
  using FunctorModelType    = CubicSplineFunctor<WorkFloatType>;
  using GridBaseAlias    = UniformGrid<WorkFloatType>;

public:
  ElectronGasJastrow(ParticleSystem& target);

  ~ElectronGasJastrow() override;

  std::string classIdentifier() const override { return "ElectronGasJastrow"; }

  bool put(xmlNodePtr cur);

  void assembleJastrowTerms(const std::string& name,
                    const std::string& UL,
                    const std::string& US,
                    const std::string& RF,
                    WorkFloatType R,
                    WorkFloatType K);

  void buildShortPart();
  void buildLongPart();

  void installHandler(std::unique_ptr<PartitionHandlerType> IncomingOwner) { partitionHandler = std::move(IncomingOwner); };

  bool hasOptimizableOrbitals() const override { return true; }
  void syncVariableIndices(const TunableParamSet& o) override;

  void gatherOptimizableRefs(UniqueTunableRefs& optim_object_refs) override
  {
    KSpacePart->gatherOptimizableRefs(optim_object_refs);
    ShortTwoBody->gatherOptimizableRefs(optim_object_refs);
  }

  LogPsiValue computeLogValue(const ParticleSystem& P,
                       ParticleSystem::ParticleDerivVec& G,
                       ParticleSystem::ParticleSecondDeriv& L) override;

  WaveAmplitude ratio(ParticleSystem& P, int iat) override;
  SpatialDeriv computeGradient(ParticleSystem& P, int iat) override;
  WaveAmplitude ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient) override;

  void commitMove(ParticleSystem& P, int iat, bool allow_delayed_update = false) override;

  void revertMove(int iat) override;

  void declareWalkerFields(ParticleSystem& P, StateBufferType& buf) override;

  LogPsiValue packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute = false) override;

  void readStateFromBuffer(ParticleSystem& P, StateBufferType& buf) override;

  std::unique_ptr<PsiPart> makeReplica(ParticleSystem& tqp) const override;

  void collectOptimizerDerivs(ParticleSystem& P,
                           const TunableParamSet& optimizable_params,
                           Vector<ValueType>& logpsi_param_derivs,
                           Vector<ValueType>& param_deriv_local_op) override
  {}

private:
  bool SpinAgnostic;
  bool OmitLongPart;
  bool OmitShortPart;
  WorkFloatType Rs;
  WorkFloatType Kc;
  WorkFloatType CutRadius;
  std::string rs_param_name;
  std::string formName;
  std::string InstanceName;

  std::unique_ptr<PartitionHandlerType> partitionHandler;
  recipCorrelator* KSpacePart;
  PsiPart* ShortTwoBody;
  FunctorModelType* shortFunctor;
  GridBaseAlias* linear_grid;
  ParticleSystem& targetParticle;
  OwnedPtrList<PsiPart> Psi;
};
}
#endif
