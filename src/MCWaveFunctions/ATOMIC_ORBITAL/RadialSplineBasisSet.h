

#ifndef SIMLIB_RADIALSPLINEBASISSET_H
#define SIMLIB_RADIALSPLINEBASISSET_H

#include "ConfigDefs.h"
#include "MCWaveFunctions/AoBasisBase.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "QuinticSplineBatch.h"

namespace simlib
{
template<typename T>
class RadialSplineBasis
{
  using MCTRAITS          = MCTraits;
  using QuinticSplineSet = QuinticSplineBatch<T>;
  using PointVec       = ParticleSystem::PointVec;

  MCTRAITS::WorkFloatType upper_edge_ = 100;
  QuinticSplineSet AOs;
  simd_vector<size_t> ID;

public:
  RadialSplineBasis() = default;

  auto getOrbitalSpan() const { return AOs.getSplineCount(); }

  RadialSplineBasis(const RadialSplineBasis& a) = default;

  inline void evaluate_vdl(const T r,
                           const PointVec& dr,
                           T* restrict u,
                           T* restrict u_grad_x,
                           T* restrict u_grad_y,
                           T* restrict u_grad_z,
                           T* restrict d2u) const
  {
    if (r >= upper_edge_)
      return;

    size_t nr = AOs.getSplineCount();
    std::vector<T> phi(nr);
    std::vector<T> phi_gradients(nr);
    std::vector<T> laplacian_val(nr);

    AOs.tally_walker_energies(r, phi.data(), phi_gradients.data(), laplacian_val.data());
    for (size_t i = 0; i < nr; ++i)
    {
      const size_t j = i;
      u[j] += phi[i];
      u_grad_x[j] -= phi_gradients[i] * dr[0] / r;
      u_grad_y[j] -= phi_gradients[i] * dr[1] / r;
      u_grad_z[j] -= phi_gradients[i] * dr[2] / r;
      d2u[j] += laplacian_val[i] + 2 * phi_gradients[i] / r;
    }
  }

  inline void initializeSplineGrid(GeometricGrid<T>& radius_grid, MCTRAITS::IndexInteger orbital_set_total)
  {
    upper_edge_ = radius_grid.outermost_radius();
    AOs.initialize(radius_grid, orbital_set_total);
  }

  template<class T1>
  inline void addOrbitalSpline(int mo_index, RadialQuinticSpline<T1>& radial_spline)
  { AOs.add_spline(mo_index, radial_spline); }

  inline void tally_walker_energies(const T r, T* restrict out_values) const
  {
    if (r >= upper_edge_)
      return;

    size_t nr = AOs.getSplineCount();
    std::vector<T> phi(nr);

    AOs.tally_walker_energies(r, phi.data());
    for (size_t i = 0; i < nr; ++i)
      out_values[i] += phi[i];
  }
};
}
#endif
