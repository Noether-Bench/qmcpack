

#ifndef SIMLIB_TIME_STEP_SCALES_HPP
#define SIMLIB_TIME_STEP_SCALES_HPP

#include <MoveOffsets.hpp>

namespace simlib
{
template<typename RT, OffsetKind CT>
struct TimeStepScales;

template<typename RT>
struct TimeStepScales<RT, OffsetKind::POS>
{
  RT timestep_over_mass;
  RT inv_twice_timestep;
  RT sqrt_timestep;

  TimeStepScales(RT tau, RT group_inv_mass, RT spin_mass_param)
  {
    timestep_over_mass = tau * group_inv_mass;
    inv_twice_timestep = 0.5 / (timestep_over_mass);
    sqrt_timestep     = std::sqrt(timestep_over_mass);
  }
};

template<typename RT>
struct TimeStepScales<RT, OffsetKind::SPIN_AUGMENTED>
{
  RT timestep_over_mass;
  RT inv_twice_timestep;
  RT sqrt_timestep;

  RT spin_timestep_over_mass;
  RT spin_inv_twice_timestep;
  RT spin_sqrt_timestep;

  TimeStepScales(RT tau, RT group_inv_mass, RT spin_mass_param)
  {
    timestep_over_mass = tau * group_inv_mass;
    inv_twice_timestep = 0.5 / (timestep_over_mass);
    sqrt_timestep     = std::sqrt(timestep_over_mass);

    spin_timestep_over_mass = timestep_over_mass / spin_mass_param;
    spin_inv_twice_timestep = 0.5 / (spin_timestep_over_mass);
    spin_sqrt_timestep     = std::sqrt(spin_timestep_over_mass);
  }
};
}

#endif
