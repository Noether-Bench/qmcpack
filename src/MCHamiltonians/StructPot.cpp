

#include "StructPot.h"
#include "MiscTools/IterHelpers.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
StructPot::StructPot(ParticleSystem& emitter)
{
  sourceParticle = &emitter;
  target_species_count = emitter.speciesRegistry().particleCount();
  KCount       = emitter.getSystemCell().getKVectors().getKPointCount();
  InverseParticles   = 1.0 / static_cast<WorkFloatType>(emitter.particleCount());
  ShellBounds     = emitter.getSystemCell().getKVectors().getShellOffsets();
  ShellCount  = ShellBounds.size() - 1;
  TotalFourier.resize(KCount);
  Fk.resize(KCount);
  ShellMag.resize(ShellCount);
  InverseShellCounts.resize(ShellCount);
  for (int ks = 0; ks < ShellCount; ks++)
  {
    ShellMag[ks]       = std::sqrt(emitter.getSystemCell().getKVectors().getKMagSquared()[ShellBounds[ks]]);
    InverseShellCounts[ks] = 1.0 / static_cast<WorkFloatType>(ShellBounds[ks + 1] - ShellBounds[ks]);
  }
}

std::unique_ptr<HamiltonianTerm> StructPot::makeReplica(ParticleSystem& P) const
{
  std::unique_ptr<StructPot> copied_instance = std::make_unique<StructPot>(*this);
  copied_instance->fillFactors();
  return copied_instance;
}

StructPot::Result_t StructPot::tally_walker_energies(ParticleSystem& P)
{
  throw std::runtime_error("StructPot::tally_walker_energies not implemented. There was an implementation with"
                           " complex-valued backingStore that may be resurrected using real-valued backingStore.");
}

bool StructPot::put(xmlNodePtr cur)
{
  CoreAttributeSet attribSet;
  attribSet.add(K_0, "k0");
  attribSet.add(V_0, "v0");
  attribSet.put(cur);
  run_log() << "KSpacePot parameters" << std::endl;
  run_log() << "  k0: " << K_0 << std::endl;
  run_log() << "  v0: " << V_0 << std::endl;
  fillFactors();
  return true;
}

bool StructPot::get(std::ostream& os) const { return true; }
}
