

#include "QuadraticTrapPotential.h"
#include "CoreData/AttributeCollection.h"


namespace simlib
{
bool QuadraticTrapPotential::put(xmlNodePtr cur)
{
  using std::sqrt;

  mass_unit_set   = -1.0;
  energy_unit_set = -1.0;
  length = -1.0;
  trap_center = 0.0;

  CoreAttributeSet attrib;
  attrib.add(mass_unit_set, "mass_unit_set");
  attrib.add(energy_unit_set, "frequency");
  attrib.add(energy_unit_set, "energy_unit_set");
  attrib.add(length, "length");
  attrib.add(trap_center, "trap_center");
  attrib.put(cur);

  if (energy_unit_set < 0.0)
    energy_unit_set = 1.0;
  if (mass_unit_set < 0.0 && length < 0.0)
    length = 1.0;
  if (mass_unit_set < 0.0)
    mass_unit_set = 1.0 / (energy_unit_set * length * length);
  else if (length < 0.0)
    length = 1.0 / sqrt(mass_unit_set * energy_unit_set);

  return true;
}


bool QuadraticTrapPotential::get(std::ostream& os) const
{
  os << "External harmonic potential" << std::endl;
  return true;
}


std::unique_ptr<HamiltonianTerm> QuadraticTrapPotential::makeReplica(ParticleSystem& P) const
{
  return std::make_unique<QuadraticTrapPotential>(*this);
}


QuadraticTrapPotential::Result_t QuadraticTrapPotential::tally_walker_energies(ParticleSystem& P)
{
    stored_value_             = 0.0;
    WorkFloatType normCoeff = .5 * energy_unit_set / (length * length);
    for (int i = 0; i < P.particleCount(); ++i)
    {
      PointVec r = P.R[i] - trap_center;
      stored_value_ += normCoeff * dot(r, r);
    }
  return stored_value_;
}



}
