

#ifndef SIMLIB_PERIODICCOULOMBSINGLETON_H
#define SIMLIB_PERIODICCOULOMBSINGLETON_H

#include <memory>
#include <config.h>
#include "FarField/PeriodicHandlerBase.h"
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/RadialGridFunctor.h"
#include "MathKernels/Radial/Cubic1DFunctor.h"
#include "MathKernels/Radial/RadialLinearSpline.h"

namespace simlib
{
struct PeriodicCoulombSingleton
{
  DECLARE_PRECISION_TYPES

  using PeriodicHandlerType  = PeriodicHandlerBase;
  using GridBaseAlias       = UniformGrid<coordRealType>;
  using RadialSplineType = Cubic1DFunctor<coordRealType>;

  enum handler_kind
  {
    PIECEWISE_PARTITION = 0,
    LATTICE_SUM_3D,
    SHORT_RANGE_PARTITION,
    SLAB_LATTICE_SUM,
    LATTICE_SUM_2D
  };
  static handler_kind selected_kind;
  static std::unique_ptr<PeriodicHandlerType> MainHandler;
  static std::unique_ptr<PeriodicHandlerType> GradHandler;
  static std::unique_ptr<PeriodicHandlerType> getMainHandler(ParticleSystem& ref);
  static std::unique_ptr<PeriodicHandlerType> getGradHandler(ParticleSystem& ref);
  static bool isSlabMode() { return PeriodicCoulombSingleton::selected_kind == PeriodicCoulombSingleton::SLAB_LATTICE_SUM; }


  static std::unique_ptr<RadialSplineType> createRadialSpline(const PeriodicHandlerType* aLR,
                                                            fullPrecisionReal cut_radius,
                                                            const GridBaseAlias& built_grid);
  static std::unique_ptr<RadialSplineType> createRadialDerivSpline(const PeriodicHandlerType* aLR,
                                                                 fullPrecisionReal cut_radius,
                                                                 const GridBaseAlias& built_grid);
};

}
#endif
