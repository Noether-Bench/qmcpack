

#ifndef SIMLIB_STRUCT_POT_H
#define SIMLIB_STRUCT_POT_H
#include "MCHamiltonians/HamiltonianTerm.h"
#include "FarField/FourierDensity.h"
namespace simlib
{
class StructPot : public TermDependsOnlyOnParticleSet
{
public:
  StructPot(ParticleSystem& electron_particle_ref);

  std::string classIdentifier() const override { return "StructPot"; }

  [[noreturn]] Result_t tally_walker_energies(ParticleSystem& P) override;

  bool put(xmlNodePtr cur) override;
  bool get(std::ostream& os) const override;
  std::unique_ptr<HamiltonianTerm> makeReplica(ParticleSystem& P) const final;

  inline void fillFactors()
  {
    for (int ki = 0; ki < KCount; ki++)
    {
      WorkFloatType k = dot(sourceParticle->getSystemCell().getKVectors().getCartKPoints()[ki],
                       sourceParticle->getSystemCell().getKVectors().getCartKPoints()[ki]);
      k          = std::sqrt(k) - K_0;
      Fk[ki]     = InverseParticles * V_0 * std::exp(-k * k);
    }
  }


protected:
  ParticleSystem* sourceParticle;
  int target_species_count;
  int KCount;
  int ShellCount;
  WorkFloatType InverseParticles;
  std::vector<int> ShellBounds;
  std::vector<WorkFloatType> ShellMag;
  std::vector<WorkFloatType> InverseShellCounts;
  Vector<ComplexNum> TotalFourier;
  Vector<WorkFloatType> Fk;
  WorkFloatType V_0, K_0;
  void resize();

  bool collectables_enabled;
};

}
#endif
