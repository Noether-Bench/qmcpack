

#ifndef SIMLIB_FLUX_INVARIANT_H
#define SIMLIB_FLUX_INVARIANT_H

#include "SpatialSets/ParticleSystem.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "CPU/PosArrayOps.h"

namespace simlib
{
using WP = WalkerSlots::SlotIndex;

struct FluxInvariant : public TermDependsOnlyOnParticleSet
{
  FluxInvariant() {}
  ~FluxInvariant() override {}

  std::string classIdentifier() const override { return "FluxInvariant"; }

  Result_t tally_walker_energies(ParticleSystem& P) override
  {
    WorkFloatType gradient_magnitude_sq = Dot(P.G, P.G);
    WorkFloatType lap    = Sum(P.L);
#ifdef MC_COMPLEX
    WorkFloatType grad_norm_sq_conj = RealDotProd(P.G, P.G);
    stored_value_             = lap + gradient_magnitude_sq + grad_norm_sq_conj;
#else
    stored_value_ = lap + 2 * gradient_magnitude_sq;
#endif
    return 0.0;
  }

  bool put(xmlNodePtr cur) override { return true; }

  bool get(std::ostream& os) const override
  {
    os << "FluxInvariant";
    return true;
  }

  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& qp) const final
  {
    return std::make_unique<FluxInvariant>();
  }
};
}
#endif
