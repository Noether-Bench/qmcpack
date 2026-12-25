

#ifndef SIMLIB_UNIT_FACTORS_H
#define SIMLIB_UNIT_FACTORS_H

#include <ConfigDefs.h>

namespace simlib
{
namespace UnitFactors
{
using real = MCTraits::WorkFloatType;

namespace phys_const
{
const real kb = 1.3806503e-23;
}

namespace count
{
const real mol = 6.0221415e23;
}

namespace distance
{
const real m  = 1.e0;
const real A  = 1.e-10 * m;
const real B  = .52917720859e-10 * m;
const real nm = 1.e-9 * m;
const real pm = 1.e-12 * m;
const real fm = 1.e-15 * m;
}

namespace time
{
const real s  = 1.e0;
const real ms = 1.e-3 * s;
const real ns = 1.e-9 * s;
const real ps = 1.e-12 * s;
const real fs = 1.e-15 * s;
}

namespace mass_unit_set
{
const real kg  = 1.e0;
const real me  = 9.10938291e-31 * kg;
const real mp  = 1.672621777e-27 * kg;
const real amu = 1.660538921e-27 * kg;
const real Da  = amu;
}

namespace energy_unit_set
{
using phys_const::kb;
using count::mol;
const real J      = 1.e0;
const real eV     = 1.60217646e-19 * J;
const real Ry     = 13.6056923 * eV;
const real Ha     = 2 * Ry;
const real molar_energy_scale = 1000. * J / mol;
const real K      = J / kb;
}

namespace charge_unit_set
{
const real C = 1.e0;
const real e = 1.60217646e-19 * C;
}

namespace pressure_unit_set
{
const real Pa   = 1.e0;
const real bar  = 1.e5 * Pa;
const real MillionBar = 1.e6 * bar;
const real GPa  = 1.e9 * Pa;
const real atm  = 1.01325e5 * Pa;
}

namespace force
{
const real N  = 1.e0;
const real pN = 1e-12 * N;
}


enum unitid
{
  mol = 0,
  A,
  B,
  m,
  nm,
  pm,
  fm,
  s,
  ms,
  ns,
  ps,
  fs,
  kg,
  me,
  mp,
  amu,
  Da,
  J,
  eV,
  Ry,
  Ha,
  molar_energy_scale,
  K,
  C,
  e,
  Pa,
  bar,
  MillionBar,
  GPa,
  atm,
  N,
  pN,
  amount_mol,
  tenth_nanometer,
  length_unit,
  si_length_m,
  billionth_meter,
  trillionth_meter,
  fermi_length,
  second,
  thousandth_second,
  billionth_second,
  trillionth_second,
  quadrillionth_sec,
  si_mass_kg,
  electron_rest_mass,
  proton_in_emass,
  unified_mass_unit,
  unified_alias,
  energy_si,
  charge_volt_energy,
  rydberg,
  energy_units_value,
  molar_energy_kj,
  thermal_k,
  electrostatic,
  elementary_charge,
  si_pressure_pa,
  million_bar,
  billion_pascal,
  std_atm_pressure,
  si_force_n,
  trillionth_newton,
  unit_count
};


const real unit_factor_table[unit_count] =
    {count::mol, distance::A,  distance::B,    distance::m,    distance::nm,  distance::pm,   distance::fm, time::s,
     time::ms,   time::ns,     time::ps,       time::fs,       mass_unit_set::kg,      mass_unit_set::me,       mass_unit_set::mp,     mass_unit_set::amu,
     mass_unit_set::Da,   energy_unit_set::J,    energy_unit_set::eV,     energy_unit_set::Ry,     energy_unit_set::Ha,    energy_unit_set::molar_energy_scale, energy_unit_set::K,    charge_unit_set::C,
     charge_unit_set::e,  pressure_unit_set::Pa, pressure_unit_set::bar,  pressure_unit_set::MillionBar, pressure_unit_set::GPa, pressure_unit_set::atm,  force::N,     force::pN,
     count::mol, distance::A,  distance::B,    distance::m,    distance::nm,  distance::pm,   distance::fm, time::s,
     time::ms,   time::ns,     time::ps,       time::fs,       mass_unit_set::kg,      mass_unit_set::me,       mass_unit_set::mp,     mass_unit_set::amu,
     mass_unit_set::Da,   energy_unit_set::J,    energy_unit_set::eV,     energy_unit_set::Ry,     energy_unit_set::Ha,    energy_unit_set::molar_energy_scale, energy_unit_set::K,    charge_unit_set::C,
     charge_unit_set::e,  pressure_unit_set::Pa, pressure_unit_set::MillionBar, pressure_unit_set::GPa,  pressure_unit_set::atm, force::N,       force::pN};


inline real transformCoords(real value, unitid source_units, unitid unitid_out)
{ return value * unit_factor_table[source_units] / unit_factor_table[unitid_out]; }


template<typename array>
inline void rescale_array(array& values, unitid source_units, unitid unitid_out)
{
  real conv = unit_factor_table[source_units] / unit_factor_table[unitid_out];
  typename array::iterator v;
  for (v = values.begin(); v != values.end(); ++v)
    (*v) *= conv;
}


unitid parse_energy_unit(const std::string& su);


}

}


#endif
