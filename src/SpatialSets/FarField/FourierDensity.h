

#ifndef SIMLIB_FOURIER_DENSITY_H
#define SIMLIB_FOURIER_DENSITY_H

#include "CoreContainers/CoreMatrix.h"
#include "ConfigDefs.h"
#include "FarField/ModePhaseTable.h"
#include <WallTimer.h>
#include <type_traits/template_kinds.hpp>

namespace simlib
{
class ParticleSystem;
template<typename T>
class KSpaceGridT;

class FourierDensity : public MCTraits
{
public:
  using KSpaceGrid = KSpaceGridT<WorkFloatType>;

  int periodicity_kind;
  Table2D<WorkFloatType> density_real, sk_density_imag;
  explicit FourierDensity(const KSpaceGrid& kvector_set);
  ~FourierDensity();

  void refreshAllFactors(const ParticleSystem& P);

  static void batch_refreshAllFactors(const RefListWithHead<FourierDensity>& struct_factor_list,
                               const RefListWithHead<ParticleSystem>& particle_sets);

private:
  void computeFourierDensity(const ParticleSystem& P);

  const KSpaceGrid& kvec_store_;
  ModePhaseTable<MCTraits::DIM, 64> mode_phase_;
  WallTimer& refresh_timer_;
};

}

#endif
