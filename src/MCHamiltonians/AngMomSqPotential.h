

#ifndef SIMLIB_ANGMOM_SQ_POTENTIAL_H
#define SIMLIB_ANGMOM_SQ_POTENTIAL_H
#include "SpatialSets/ParticleSystem.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/RadialLinearSpline.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include "MCWaveFunctions/TrialWF.h"
#include <memory>
#include <utility>

namespace simlib
{
struct AngMomRadialPotential : public MCTraits
{
  using GridBaseAlias            = Grid1DBase<WorkFloatType>;
  using RadialSplinePotential = Cubic1DFunctor<WorkFloatType>;

  std::unique_ptr<RadialSplinePotential> vL2;
  WorkFloatType cut_radius;

  WorkFloatType tally_walker_energies(WorkFloatType r) { return vL2->evaluateSpline(r); }

  WorkFloatType evaluate_cutoff(WorkFloatType r)
  {
    if (r < cut_radius)
      return vL2->evaluateSpline(r);
    else
      return 0.0;
  }

  AngMomRadialPotential* makeReplica() const
  {
    auto c = std::make_unique<AngMomRadialPotential>();
    c->vL2.reset(vL2->makeReplica());
    c->cut_radius = cut_radius;
    return c.release();
  }
};



struct AngMomSqPotential : public HamiltonianTerm
{
  const ParticleSystem& IonSetRef;
  int IonCount;
  int distTableIndex;
  std::vector<std::unique_ptr<AngMomRadialPotential>> RadialSet;
  std::vector<AngMomRadialPotential*> PP;

  AngMomSqPotential(const ParticleSystem& ion_pset_ptr, ParticleSystem& els);

  std::string classIdentifier() const override { return "AngMomSqPotential"; }

  Result_t tally_walker_energies(TrialWF& psi, ParticleSystem& P) override;

  std::pair<SpatialTensor, PointVec> evaluateDiffDrift(ParticleSystem& P, int iel);
  SpatialTensor evaluateDiffusion(ParticleSystem& P, int iel);

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "AngMomSqPotential: " << IonSetRef.displayName();
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp, TrialWF& psi) const final;

  void add(int speciesOrdinal, std::unique_ptr<AngMomRadialPotential>&& short_pot);
};
}
#endif
