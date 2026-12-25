

#ifndef SIMLIB_PSEUDO_OPERATOR_SETUP_H
#define SIMLIB_PSEUDO_OPERATOR_SETUP_H
#include "ConfigDefs.h"
#include "MCHamiltonians/Pseudo/LocalCorePotential.h"
#include "MCHamiltonians/Pseudo/PseudoCoreOperator.h"
#include "MCHamiltonians/Pseudo/SpinOrbitPseudopotential.h"
#include "MCHamiltonians/AngMomSqPotential.h"
namespace simlib
{
class MCHamiltonian;
class ParticleSystem;
class TrialWF;

struct PseudoOperatorSetup : public MpiContextHolder, public MCTraits
{
  using RadialSplinePotential = LocalCorePotential::RadialSplinePotential;
  using GridBaseAlias            = LocalCorePotential::GridBaseAlias;
  bool hasLocalTerm;
  bool hasNonlocalTerm;
  bool hasSpinOrbitTerm;
  bool hasLSquaredPot;
  bool spin_exact_mode;

  MCHamiltonian& target_hamiltonian;
  ParticleSystem& IonSetRef;
  ParticleSystem& targetParticle;

  std::vector<WorkFloatType> effectiveCharges;
  std::vector<std::unique_ptr<RadialSplinePotential>> localComponents;
  std::vector<std::unique_ptr<PseudoCoreComponent>> nonlocalComponents;
  std::vector<std::unique_ptr<SpinOrbitComponent>> spinOrbitParts;
  std::vector<std::unique_ptr<AngMomRadialPotential>> LSquaredPot;

  PseudoOperatorSetup(MCHamiltonian& h, ParticleSystem& ion_pset_ptr, ParticleSystem& els, MpiContext& c);
  ~PseudoOperatorSetup();

  bool put(xmlNodePtr cur);

  void readXmlPseudo(xmlNodePtr cur);
};
}
#endif
