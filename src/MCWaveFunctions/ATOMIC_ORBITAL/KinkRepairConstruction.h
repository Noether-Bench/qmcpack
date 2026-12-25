

#ifndef SIMLIB_KINK_REPAIR_CONSTRUCTOR_H
#define SIMLIB_KINK_REPAIR_CONSTRUCTOR_H

#include <tuple>
#include "LinearComboOrbitalSet.h"
#include "CuspCorrectedOrbitalSet.h"
#include "KinkRepair.h"

class MpiContext;
namespace simlib
{

class ParticleSystem;
void broadcastKinkInfo(KinkRepairParameters& param, MpiContext& ParallelContext, int root);

class MolecularOrbitalProbe
{
  using WorkFloatType    = MCTraits::WorkFloatType;
  using ValueType   = MCTraits::ValueType;
  using SpatialDeriv    = MCTraits::SpatialDeriv;
  using OrbitalValues = OrbitalTypeTraits<ValueType>::OrbitalValues;
  using OrbitalGradients  = OrbitalTypeTraits<ValueType>::OrbitalGradients;
  using OrbitalSetPtr   = ORBITALSet*;

public:
  WorkFloatType phi(WorkFloatType r)
  {
    FixedVector<WorkFloatType, 3> dr = 0;
    dr[0]                      = r;

    targetParticle->R[0] = sourceParticle->R[curAtom];
    targetParticle->proposeMove(0, dr);
    orbSetPtr->evaluateValuesOnly(*targetParticle, 0, valBuf);

    return valBuf[curOrbIdx];
  }

  std::tuple<WorkFloatType, SpatialDeriv, WorkFloatType> eval_vdl(WorkFloatType r)
  {
    FixedVector<WorkFloatType, 3> dr = 0;
    dr[0]                      = r;

    targetParticle->R[0] = sourceParticle->R[curAtom];
    targetParticle->proposeMove(0, dr);
    orbSetPtr->evaluateVdl(*targetParticle, 0, valBuf, particle_grads, lapBuf);

    return {valBuf[curOrbIdx], particle_grads[curOrbIdx], lapBuf[curOrbIdx]};
  }

  MolecularOrbitalProbe(ParticleSystem* targetSampleSet, ParticleSystem* sourceSystem, OrbitalSetPtr Phi)
      : targetParticle(targetSampleSet), sourceParticle(sourceSystem), curOrbIdx(0), curAtom(0)
  {
    orbSetPtr     = Phi;
    int orbital_total = orbSetPtr->getOrbitalExtent();
    valBuf.resize(orbital_total);
    particle_grads.resize(orbital_total);
    lapBuf.resize(orbital_total);
  }

  void selectAtomOrbital(int atomIdx, int orbitalIndex)
  {
    curAtom = atomIdx;
    curOrbIdx    = orbitalIndex;
  }

private:
  OrbitalValues valBuf;
  OrbitalGradients particle_grads;
  OrbitalValues lapBuf;

  ParticleSystem* targetParticle;
  ParticleSystem* sourceParticle;

  int curOrbIdx;

  int curAtom;

  OrbitalSetPtr orbSetPtr;
};

bool readKinkInfo(const std::string& kinkInfoFile,
                  const std::string& orbitalSetLabel,
                  int OrbitalSetExtent,
                  Table2D<KinkRepairParameters>& info);

void saveKink(const std::string& filename, const Table2D<KinkRepairParameters>& info, const std::string& id);

void splitOrbSmooth(int trap_center, const std::vector<bool>& centerFlags, LinearComboOrbitalSet& phi, LinearComboOrbitalSet& eta);

void stripSTypeOrbitals(const std::vector<bool>& centerFlags, LinearComboOrbitalSet& Phi);

void tabulateRadialOrbital(ParticleSystem* targetSampleSet,
                         ParticleSystem* sourceSystem,
                         ORBITALSet* Phi,
                         int curAtom_,
                         int curOrbIdx_,
                         const KinkRepairParameters& data,
                         Vector<MCTraits::WorkFloatType>& radial_sample_points,
                         Vector<MCTraits::WorkFloatType>& radial_vals);

using WorkFloatType    = MCTraits::WorkFloatType;
using ValueType   = MCTraits::ValueType;
using SpatialDeriv    = MCTraits::SpatialDeriv;
using OrbitalValues = OrbitalTypeTraits<ValueType>::OrbitalValues;

WorkFloatType idealEnergyAtRadius(WorkFloatType r, WorkFloatType Z, WorkFloatType idealEnergyOffset);

void fillIdealLocalEnergy(WorkFloatType Z, WorkFloatType Rc, WorkFloatType origLocalEnergyAtCut, const OrbitalValues& pos, OrbitalValues& idealLocalEnergy);

void buildFitInputs(WorkFloatType valAtCut,
           SpatialDeriv gradAtCut,
           ValueType lapAtCut,
           WorkFloatType Rc,
           WorkFloatType Z,
           WorkFloatType C,
           WorkFloatType valAtOrigin,
           WorkFloatType smoothAtOrigin,
           FixedVector<ValueType, 5>& X);

void fitInputsToCoeffs(const FixedVector<ValueType, 5>& X, WorkFloatType Rc, FixedVector<ValueType, 5>& alpha);

WorkFloatType effectiveCharge(WorkFloatType Z, WorkFloatType smoothAtZero, WorkFloatType correctedValAtZero);

WorkFloatType correctedOrbital(const KinkRepair& cusp_value, WorkFloatType r, MolecularOrbitalProbe& orbProbe);

void fillCurrentLocalEnergy(KinkRepair& cusp_value,
                           MolecularOrbitalProbe& orbProbe,
                           WorkFloatType EffectiveCharge,
                           WorkFloatType Rc,
                           WorkFloatType origEnergyAtCut,
                           const OrbitalValues& pos,
                           OrbitalValues& curLocalEnergy);

WorkFloatType evalOrigLocalEnergy(const OrbitalValues& pos,
                                WorkFloatType EffectiveCharge,
                                WorkFloatType Rc,
                                MolecularOrbitalProbe& orbProbe,
                                OrbitalValues& origEnergyVec);

WorkFloatType computeEnergyResidual(const OrbitalValues& curLocalEnergy, const OrbitalValues& idealLocalEnergy);


WorkFloatType fitCorrectionAtOrigin(KinkRepair& cusp_value,
                              MolecularOrbitalProbe& orbProbe,
                              WorkFloatType Z,
                              WorkFloatType smoothAtOrigin,
                              OrbitalValues& pos,
                              OrbitalValues& curLocalEnergy,
                              OrbitalValues& idealLocalEnergy,
                              WorkFloatType startOrigVal);


void fitCutRadius(KinkRepair& cusp_value,
                   MolecularOrbitalProbe& orbProbe,
                   WorkFloatType Z,
                   WorkFloatType cut_radius_init,
                   WorkFloatType cut_radius_max,
                   WorkFloatType smoothAtOrigin,
                   OrbitalValues& pos,
                   OrbitalValues& curLocalEnergy,
                   OrbitalValues& idealLocalEnergy);

void applyKinkRepair(const Table2D<KinkRepairParameters>& info,
                         ParticleSystem& targetParticle,
                         ParticleSystem& sourceParticle,
                         LinearComboOrbitalSet& linCombSet,
                         SoaCuspPatch& cusp_value,
                         const std::string& id);

void generateKinkInfo(Table2D<KinkRepairParameters>& info,
                      const ParticleSystem& targetParticle,
                      const ParticleSystem& sourceParticle,
                      const LinearComboOrbitalSet& linCombSet,
                      const std::string& id,
                      MpiContext& ParallelContext);

}

#endif
