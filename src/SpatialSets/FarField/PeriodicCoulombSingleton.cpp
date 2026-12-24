

#include "PeriodicCoulombSingleton.h"
#include "FarField/LongRangeFitted.h"
#include "FarField/LongRangeCoulomb.h"
#include "FarField/CoulombSplitQuasi2D.h"
#include "FarField/CoulombSplit3D.h"
#include "FarField/CoulombSplit2D.h"
#include <numeric>
#include <mutex>
namespace simlib
{
std::unique_ptr<PeriodicCoulombSingleton::PeriodicHandlerType> PeriodicCoulombSingleton::MainHandler;
std::unique_ptr<PeriodicCoulombSingleton::PeriodicHandlerType> PeriodicCoulombSingleton::GradHandler;
PeriodicCoulombSingleton::handler_kind PeriodicCoulombSingleton::selected_kind = PIECEWISE_PARTITION;
template<class T = double>
struct CoulombKernel
{
  T FourierScale;
  inline CoulombKernel() {}
  void reset(ParticleSystem& ref) { FourierScale = 4.0 * M_PI / ref.getLongRangeBox().CellMeasure; }
  void reset(ParticleSystem& ref, T rs) { FourierScale = 4.0 * M_PI / ref.getLongRangeBox().CellMeasure; }
  inline T kernel_deriv(T k) const { return -2 * FourierScale / k / k / k; }
  inline T antiderivative_r(T r) const { return 0.5 * r * r; }
  inline T operator()(T r, T inv_radius) const { return inv_radius; }
  inline T df(T r) const { return -1.0 / (r * r); }
  inline T Vk(T k) const { return FourierScale / (k * k); }
  inline T Fk(T k, T rc) const { return FourierScale / (k * k) * std::cos(k * rc); }
  inline T Xk(T k, T rc) const { return -FourierScale / (k * k) * std::cos(k * rc); }
};

std::unique_ptr<PeriodicCoulombSingleton::PeriodicHandlerType> PeriodicCoulombSingleton::getMainHandler(ParticleSystem& ref)
{
  if (MainHandler == 0)
  {
    switch (selected_kind)
    {
    case PIECEWISE_PARTITION:
      run_log() << "\n  Creating MainHandler with the Esler Optimized Splitting. " << std::endl;
      MainHandler = std::make_unique<LongRangeFitted<CoulombKernel<fullPrecisionReal>, OptimalKnotBasis>>(ref);
      break;
    case LATTICE_SUM_3D:
      run_log() << "\n  Creating MainHandler with the 3D Ewald Splitting. " << std::endl;
      MainHandler = std::make_unique<CoulombSplit3D>(ref);
      break;
    case SHORT_RANGE_PARTITION:
      run_log() << "\n  Creating MainHandler with the Natoli Optimized Splitting. " << std::endl;
      MainHandler = std::make_unique<LongRangeCoulomb<CoulombKernel<fullPrecisionReal>, PiecewiseShortRangeCoulombBasis>>(ref);
      break;
    case LATTICE_SUM_2D:
      run_log() << "\n  Creating MainHandler with the 2D Ewald Splitting. " << std::endl;
      MainHandler = std::make_unique<CoulombSplit2D>(ref);
      break;
    case SLAB_LATTICE_SUM:
      run_log() << "\n   Creating MainHandler using quasi-2D Ewald method for the slab. " << std::endl;
      MainHandler = std::make_unique<CoulombSplitQuasi2D>(ref);
      break;
    default:
      RUN_ABORT("\n  Long range breakup method not recognized.\n");
    }
    MainHandler->initSplit(ref);
    return std::unique_ptr<PeriodicHandlerType>(MainHandler->makeReplica(ref));
  }
  else
  {
    run_log() << "  Clone MainHandler. " << std::endl;
    return std::unique_ptr<PeriodicHandlerType>(MainHandler->makeReplica(ref));
  }
}

std::unique_ptr<PeriodicCoulombSingleton::PeriodicHandlerType> PeriodicCoulombSingleton::getGradHandler(ParticleSystem& ref)
{
  static std::mutex grad_handler_mutex;
  std::lock_guard<std::mutex> lock(grad_handler_mutex);
  if (GradHandler == 0)
  {
    if (selected_kind == LATTICE_SUM_3D)
    {
      run_log() << "\n  Creating GradHandler with the 3D Ewald Splitting. " << std::endl;
      GradHandler = std::make_unique<CoulombSplit3D>(ref);
    }
    else if (selected_kind == SHORT_RANGE_PARTITION)
    {
      run_log() << "\n  Creating GradHandler with the Natoli Optimized Splitting. " << std::endl;
      GradHandler = std::make_unique<LongRangeCoulomb<CoulombKernel<fullPrecisionReal>, PiecewiseShortRangeCoulombBasis>>(ref);
    }
    else if (selected_kind == PIECEWISE_PARTITION)
    {
      RUN_ABORT(
          "\n  Derivatives (forces, stress tensor) are not supported with the Esler Optimized Splitting (the default).\n"
          "  Select a derivative-capable handler, e.g. <run_option name=\"long_range_method\">periodic_coulomb_sum</run_option> in "
          "<periodic_cell>.\n");
    }
    else
    {
      RUN_ABORT("\n  Long range breakup method for derivatives not recognized.\n");
    }
    GradHandler->initSplit(ref);
    return std::unique_ptr<PeriodicHandlerType>(GradHandler->makeReplica(ref));
  }
  else
  {
    return std::unique_ptr<PeriodicHandlerType>(GradHandler->makeReplica(ref));
  }
}

template<typename T>
std::unique_ptr<Cubic1DFunctor<T>> createRadialSpline_impl(const PeriodicHandlerBase* aLR,
                                                              T cut_radius,
                                                              const UniformGrid<T>& built_grid)
{
  using cubic_radial_spline = Cubic1DFunctor<T>;
  const int ng = built_grid.size();
  std::vector<T> v(ng);
  T r = built_grid[0];
  v[0] = (r > std::numeric_limits<T>::epsilon()) ? r * aLR->tally_walker_energies(r, 1.0 / r) : 0.0;
  for (int ig = 1; ig < ng - 1; ig++)
  {
    r     = built_grid[ig];
    v[ig] = r * aLR->tally_walker_energies(r, 1.0 / r);
  }
  v[0]      = 2.0 * v[1] - v[2];
  v[ng - 1] = 0.0;
  auto V0   = std::make_unique<cubic_radial_spline>(built_grid.makeReplica(), v);
  T boundary_slope   = (v[1] - v[0]) / (built_grid[1] - built_grid[0]);
  V0->spline(0, boundary_slope, ng - 1, 0.0);
  return V0;
}

template<typename T>
std::unique_ptr<Cubic1DFunctor<T>> createRadialDerivSpline_impl(const PeriodicHandlerBase* aLR,
                                                                   T cut_radius,
                                                                   const UniformGrid<T>& built_grid)
{
  using cubic_radial_spline = Cubic1DFunctor<T>;
  int ng = built_grid.size();
  std::vector<T> v(ng);
  T r = built_grid[0];
  v[0] = (r > std::numeric_limits<T>::epsilon()) ? r * aLR->tally_walker_energies(r, 1.0 / r) : 0.0;
  T taylor_value(0.0);
  T taylor_slope(0.0);

  for (int ig = 1; ig < ng - 1; ig++)
  {
    r       = built_grid[ig];
    taylor_value   = aLR->tally_walker_energies(r, 1.0 / r);
    taylor_slope = aLR->shortDeriv(r, 1 / r);

    v[ig] = taylor_value + taylor_slope * r;
  }
  v[0]      = 2.0 * v[1] - v[2];
  v[ng - 1] = 0.0;
  auto dV0  = std::make_unique<cubic_radial_spline>(built_grid.makeReplica(), v);
  T boundary_slope   = (v[1] - v[0]) / (built_grid[1] - built_grid[0]);
  dV0->spline(0, boundary_slope, ng - 1, 0.0);
  return dV0;
}


std::unique_ptr<PeriodicCoulombSingleton::RadialSplineType> PeriodicCoulombSingleton::createRadialSpline(const PeriodicHandlerType* aLR,
                                                                                           fullPrecisionReal cut_radius,
                                                                                           const GridBaseAlias& built_grid)
{
  return createRadialSpline_impl(aLR, static_cast<coordRealType>(cut_radius), built_grid);
}

std::unique_ptr<PeriodicCoulombSingleton::RadialSplineType> PeriodicCoulombSingleton::createRadialDerivSpline(
    const PeriodicHandlerType* aLR,
    fullPrecisionReal cut_radius,
    const GridBaseAlias& built_grid)
{
  return createRadialDerivSpline_impl(aLR, static_cast<coordRealType>(cut_radius), built_grid);
}


}
