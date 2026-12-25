


#include "ElectronGasJastrow.h"
#include "MCWaveFunctions/PsiPartBuilder.h"
#include "MCWaveFunctions/Correlator/PairJastrow.h"
#include "MCWaveFunctions/Correlator/LongRangePartitionUtilities.h"
#include "MCWaveFunctions/Correlator/ResampledSplineFunctors.h"
#include "MCWaveFunctions/Correlator/CubicSplineFunctor.h"
#include "FarField/LongRangeFitted.h"
#include "FarField/LongRangeRandomPhaseFitted.h"
#include "MiscTools/IterHelpers.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/XmlParamTable.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
ElectronGasJastrow::ElectronGasJastrow(ParticleSystem& target) : targetParticle(target) {}

ElectronGasJastrow::~ElectronGasJastrow() = default;

void ElectronGasJastrow::buildLongPart()
{
  recipCorrelator::SymmetryMode singleBodySymmetry, pairBodySymmetry;
  bool singleBodySpinDep, pairBodySpinDep;
  singleBodySymmetry = recipCorrelator::SPHERICAL_SYMM;
  pairBodySymmetry = recipCorrelator::SPHERICAL_SYMM;
  singleBodySpinDep = false;
  pairBodySpinDep = false;
  auto kspace_part_uptr =
      std::make_unique<recipCorrelator>(targetParticle, targetParticle,
                                      recipCorrelator::TermSettings{"cG1", {singleBodySymmetry, -1}, singleBodySpinDep},
                                      recipCorrelator::TermSettings{"cG2", {pairBodySymmetry, Kc}, pairBodySpinDep});
  KSpacePart = kspace_part_uptr.get();
  std::vector<WorkFloatType> singleBodyCoefs, pairBodyCoefs;
  pairBodyCoefs.resize(partitionHandler->ShellCount);
  WorkFloatType negCellVolume = -targetParticle.cellLattice().CellMeasure;
  for (size_t is = 0; is < partitionHandler->ShellCount; is++)
  {
    pairBodyCoefs[is] = negCellVolume * partitionHandler->Shell_kernel[is];
  }
  KSpacePart->assignWeights(singleBodyCoefs, pairBodyCoefs);
  Psi.push_back(std::move(kspace_part_uptr));
}

void ElectronGasJastrow::buildShortPart()
{
  run_log() << "  Adding Short Range part of RPA function" << std::endl;
  WorkFloatType tiny = 1e-6;
  CutRadius          = partitionHandler->get_cutoff() - tiny;
  auto short_functor_uptr = std::make_unique<FunctorModelType>(estimator_name_ + "_short");
  shortFunctor           = short_functor_uptr.get();
  ShortRangeAdapter<WorkFloatType> SRA(partitionHandler.get());
  SRA.setRadialLimit(CutRadius);
  auto j2        = std::make_unique<PairJastrow<WorkFloatType>>("RPA", targetParticle, false);
  size_t param_tally  = 12;
  size_t grid_point_total    = 100;
  WorkFloatType cusp_value  = SRA.df(0);
  WorkFloatType delta = CutRadius / static_cast<double>(grid_point_total);
  std::vector<WorkFloatType> X(grid_point_total + 1), Y(grid_point_total + 1);
  for (size_t i = 0; i < grid_point_total; ++i)
  {
    X[i] = i * delta;
    Y[i] = SRA.tally_walker_energies(X[i]);
  }
  X[grid_point_total]              = grid_point_total * delta;
  Y[grid_point_total]              = 0.0;
  std::string functor_kind = "rpa";
  std::string initUseFlag    = "no";
  shortFunctor->initialize(param_tally, X, Y, cusp_value, CutRadius + tiny, functor_kind, initUseFlag);
  for (size_t i = 0; i < grid_point_total; ++i)
  {
    X[i] = i * delta;
    Y[i] = SRA.tally_walker_energies(X[i]);
  }
  j2->addProfile(0, 0, std::move(short_functor_uptr));
  ShortTwoBody = j2.get();
  Psi.push_back(std::move(j2));
}

std::unique_ptr<PsiPart> ElectronGasJastrow::makeReplica(ParticleSystem& tpq) const
{
  std::unique_ptr<PartitionHandlerType> stagingHandler;
  if (formName == "yukawa" || formName == "breakup")
  {
    stagingHandler =
        std::make_unique<LongRangeFitted<ScreenedPartition<WorkFloatType>, OptimalKnotBasis>>(dynamic_cast<const LongRangeFitted<
                                                                                 ScreenedPartition<WorkFloatType>, OptimalKnotBasis>&>(
                                                                                 *partitionHandler),
                                                                             tpq);
  }
  else if (formName == "rpa")
  {
    stagingHandler =
        std::make_unique<LongRangeRandomPhaseFitted<RandomPhasePartition<WorkFloatType>, OptimalKnotBasis>>(dynamic_cast<const LongRangeRandomPhaseFitted<
                                                                                 RandomPhasePartition<WorkFloatType>, OptimalKnotBasis>&>(
                                                                                 *partitionHandler),
                                                                             tpq);
  }
  else if (formName == "dyukawa")
  {
    stagingHandler = std::make_unique<LongRangeFitted<
        DerivScreenedPartition<WorkFloatType>,
        OptimalKnotBasis>>(dynamic_cast<const LongRangeFitted<DerivScreenedPartition<WorkFloatType>, OptimalKnotBasis>&>(*partitionHandler), tpq);
  }
  else if (formName == "drpa")
  {
    stagingHandler = std::make_unique<LongRangeRandomPhaseFitted<
        DerivRandomPhasePartition<WorkFloatType>,
        OptimalKnotBasis>>(dynamic_cast<const LongRangeRandomPhaseFitted<DerivRandomPhasePartition<WorkFloatType>, OptimalKnotBasis>&>(*partitionHandler), tpq);
  }

  auto jastrowCopy  = std::make_unique<ElectronGasJastrow>(tpq);
  jastrowCopy->CutRadius = CutRadius;
  jastrowCopy->Kc   = Kc;
  jastrowCopy->installHandler(std::move(stagingHandler));
  if (!OmitLongPart)
    jastrowCopy->buildLongPart();
  if (!OmitShortPart)
    jastrowCopy->buildShortPart();
  return jastrowCopy;
}

bool ElectronGasJastrow::put(xmlNodePtr cur)
{
  ScopeTracer PRE("ElectronGasJastrow", "put");
  run_log() << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n";
  run_log() << "!!!  WARNING:  ElectronGasJastrow is not fully tested for production !!!\n";
  run_log() << "!!!      level calculations.  Use at your own risk!          !!!\n";
  run_log() << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n";
  InstanceName           = "RPA_Jee";
  std::string longRangeOption = "yes";
  std::string shortRangeOption = "yes";
  formName          = "rpa";
  CoreAttributeSet a;
  a.add(InstanceName, "name");
  a.add(longRangeOption, "longrange");
  a.add(shortRangeOption, "shortrange");
  a.add(formName, "function");
  a.put(cur);
  Rs                = -1.0;
  Kc                = -1.0;
  std::string rs_param_name = "RPA_rs";
  XmlParamTable params;
  params.add(Rs, "rs");
  params.add(Kc, "kc");
  params.put(cur);
  assembleJastrowTerms(InstanceName, longRangeOption, shortRangeOption, formName, Rs, Kc);
  return true;
}

void ElectronGasJastrow::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  for (int i = 0; i < Psi.size(); i++)
    Psi[i]->declareWalkerFields(P, buf);
}

ElectronGasJastrow::LogPsiValue ElectronGasJastrow::packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute)
{
  log_amplitude_ = 0.0;
  for (int i = 0; i < Psi.size(); i++)
    log_amplitude_ += Psi[i]->packToBuffer(P, buf, fullrecompute);
  return log_amplitude_;
}

void ElectronGasJastrow::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  for (int i = 0; i < Psi.size(); i++)
    Psi[i]->readStateFromBuffer(P, buf);
}

void ElectronGasJastrow::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  for (int i = 0; i < Psi.size(); i++)
    Psi[i]->commitMove(P, iat, allow_delayed_update);
}

void ElectronGasJastrow::revertMove(int iat)
{
  for (int i = 0; i < Psi.size(); i++)
    Psi[i]->revertMove(iat);
}

ElectronGasJastrow::LogPsiValue ElectronGasJastrow::computeLogValue(const ParticleSystem& P,
                                             ParticleSystem::ParticleDerivVec& G,
                                             ParticleSystem::ParticleSecondDeriv& L)
{
  log_amplitude_ = 0.0;
  for (int i = 0; i < Psi.size(); i++)
    log_amplitude_ += Psi[i]->computeLogValue(P, G, L);
  return log_amplitude_;
}

ElectronGasJastrow::WaveAmplitude ElectronGasJastrow::ratio(ParticleSystem& P, int iat)
{
  ValueType r(1.0);
  for (int i = 0; i < Psi.size(); i++)
    r *= Psi[i]->ratio(P, iat);
  return static_cast<WaveAmplitude>(r);
}

ElectronGasJastrow::SpatialDeriv ElectronGasJastrow::computeGradient(ParticleSystem& P, int iat)
{
  SpatialDeriv per_ion_gradient(0);
  for (int i = 0; i < Psi.size(); i++)
    per_ion_gradient += Psi[i]->computeGradient(P, iat);
  return per_ion_gradient;
}

ElectronGasJastrow::WaveAmplitude ElectronGasJastrow::ratioAndGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  ValueType r(1);
  for (int i = 0; i < Psi.size(); i++)
  {
    r *= Psi[i]->ratioAndGrad(P, iat, single_move_gradient);
  }
  return static_cast<WaveAmplitude>(r);
}

void ElectronGasJastrow::syncVariableIndices(const TunableParamSet& active)
{
  KSpacePart->syncVariableIndices(active);
  ShortTwoBody->syncVariableIndices(active);
}

void ElectronGasJastrow::assembleJastrowTerms(const std::string& name,
                              const std::string& UL,
                              const std::string& US,
                              const std::string& RF,
                              WorkFloatType R,
                              WorkFloatType K)
{
  std::string rs_param_name = "RPA_rs";
  InstanceName            = name;
  std::string longRangeOption  = UL;
  std::string shortRangeOption  = US;
  formName           = RF;
  Rs                = R;
  Kc                = K;
  run_log() << std::endl << "   LongRangeForm is " << formName << std::endl;
  OmitLongPart  = (longRangeOption == "no");
  OmitShortPart = (shortRangeOption == "no");
  WorkFloatType meanSpacing =
      std::pow(3.0 / 4.0 / M_PI * targetParticle.cellLattice().CellMeasure / static_cast<WorkFloatType>(targetParticle.particleCount()),
               1.0 / 3.0);
  if (Rs < 0)
  {
    if (!(targetParticle.cellLattice().periodicity_kind)) {
      std::cout << "  Error finding rs. Is this an open system?!" << std::endl;
      Rs = 100.0;
    } else {
      Rs = meanSpacing;
    }
  }
  int slot_index      = targetParticle.getSystemCell().getKVectors().getKMagSquared().size() - 1;
  double Kc_cap = std::pow(targetParticle.getSystemCell().getKVectors().getKMagSquared()[slot_index], 0.5);
  if (Kc < 0)
  {
    Kc = 2.0 * std::pow(2.25 * M_PI, 1.0 / 3.0) / meanSpacing;
  }
  if (Kc > Kc_cap)
  {
    Kc = Kc_cap;
    run_log() << "    Kc set too high. Resetting to the maximum value" << std::endl;
  }
  run_log() << "    RPAJastrowBuilder::addTwoBodyPart Rs = " << Rs << "  Kc= " << Kc << std::endl;
  if (formName == "yukawa" || formName == "breakup")
    partitionHandler = std::make_unique<LongRangeFitted<ScreenedPartition<WorkFloatType>, OptimalKnotBasis>>(targetParticle, Kc);
  else if (formName == "rpa")
    partitionHandler = std::make_unique<LongRangeRandomPhaseFitted<RandomPhasePartition<WorkFloatType>, OptimalKnotBasis>>(targetParticle, Kc);
  else if (formName == "dyukawa")
    partitionHandler = std::make_unique<LongRangeFitted<DerivScreenedPartition<WorkFloatType>, OptimalKnotBasis>>(targetParticle, Kc);
  else if (formName == "drpa")
    partitionHandler = std::make_unique<LongRangeRandomPhaseFitted<DerivRandomPhasePartition<WorkFloatType>, OptimalKnotBasis>>(targetParticle, Kc);
  else
    throw std::invalid_argument("RPAJastrowBuilder::assembleJastrowTerms:  Unrecognized rpa function type.\n");
  partitionHandler->BuildPartition(targetParticle, Rs);
  run_log() << "  Maximum K shell " << partitionHandler->ShellCount << std::endl;
  run_log() << "  Number of k vectors " << partitionHandler->Fk.size() << std::endl;
  if (!OmitLongPart)
  {
    buildLongPart();
    run_log() << "  Using FarField part" << std::endl;
  }
  if (!OmitShortPart)
  {
    buildShortPart();
    run_log() << "  Using ShortRange part" << std::endl;
  }
}

};
