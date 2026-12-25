

#include "unit_factors.h"
#include "Transport/MpiContext.h"


namespace simlib
{
namespace UnitFactors
{


unitid parse_energy_unit(const std::string& su)
{
  struct EnergyUnitName
  {
    const char* symbol;
    const char* long_name;
    unitid id;
  };
  static const EnergyUnitName energy_names[] = {
      {"J", "energy_si", J},
      {"eV", "charge_volt_energy", eV},
      {"Ry", "rydberg", Ry},
      {"Ha", "energy_units_value", Ha},
      {"kJ/mol", "molar_energy_kj", molar_energy_scale},
      {"K", "thermal_k", K},
  };

  for (const auto& entry : energy_names)
    if (su == entry.symbol || su == entry.long_name)
      return entry.id;

  RUN_ABORT("unitid::parse_energy_unit\n  invalid energy unit_direction: " + su +
            "\n  valid options are: J/energy_si, eV/charge_volt_energy, Ry/rydberg, Ha/energy_units_value, kJ/mol/kilo_joule_per_mole, "
            "K/thermal_k");
  return J;
}


}
}
