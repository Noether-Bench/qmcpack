

#ifndef SIMLIB_RESAMPLEDSPLINEFUNCTORS_H
#define SIMLIB_RESAMPLEDSPLINEFUNCTORS_H
#include "MathKernels/Radial/Grid1DBase.h"
#include "MathKernels/Radial/CubicInterp.h"
#include "RadialEvaluator.h"
#include "Transport/MpiContext.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{
template<typename RT, typename FNSPLINE>
struct ResampledSplineFunctor : public RadialEvaluator<RT>
{
  using value_type = RT;
  using FNBASE      = RadialEvaluator<RT>;
  using component_type = typename FNBASE::component_type;
  using FNBASE::cutoff_distance;
  using FNBASE::myParams;
  using axis_type = Grid1DBase<component_type>;

  int ParamCount;
  FNBASE* BaseFunc;
  mutable FNSPLINE SplineFunc;
  int GridCount;
  component_type CutoffRadius;
  component_type GridStep;
  component_type Y;
  component_type dY;
  component_type d2Y;
  ResampledSplineFunctor() : BaseFunc(0) {}

  ResampledSplineFunctor(const ResampledSplineFunctor& old)
      : RadialEvaluator<RT>(old), GridCount(old.GridCount), CutoffRadius(old.CutoffRadius), GridStep(old.GridStep)
  {
    ParamCount = 0;
    if (old.BaseFunc)
    {
      initialize(old.BaseFunc->makeReplica(), old.CutoffRadius, old.GridCount);
    }
  }

  RadialEvaluator<RT>* makeReplica() const override { return new ResampledSplineFunctor<RT, FNSPLINE>(*this); }

  ResampledSplineFunctor(FNBASE* in_, axis_type* built_grid) : BaseFunc(in_) { initialize(in_, built_grid); }

  ResampledSplineFunctor(FNBASE* in_, component_type rc, int grid_point_total) : BaseFunc(in_) { initialize(in_, rc, grid_point_total); }

  void setBaseFunc(FNBASE* in_) { BaseFunc = in_; }

  void registerVariablesExclusive(TunableParamSet& active) override
  {
    if (BaseFunc)
      BaseFunc->registerVariablesExclusive(active);
  }

  void initialize(FNBASE* in_, axis_type* built_grid) { initialize(in_, built_grid->outermost_radius(), built_grid->size()); }

  void initialize(FNBASE* in_, component_type outermost_radius, int grid_point_total)
  {
    BaseFunc        = in_;
    CutoffRadius          = outermost_radius;
    GridCount = grid_point_total;
    GridStep     = CutoffRadius / static_cast<component_type>(GridCount - 1);
    reset();
  }

  void reset() override
  {
    if (BaseFunc)
    {
      typename FNSPLINE::container_type gridValues(GridCount);
      component_type r = 0;
      for (int i = 0; i < GridCount; i++, r += GridStep)
      {
        gridValues[i] = BaseFunc->f(r);
      }
      SplineFunc.Init(0.0, CutoffRadius, gridValues, true, BaseFunc->df(0.0), 0.0);
    }
    else
    {
      RUN_ABORT("ResampledSplineFunctor::reset has no input functor");
    }
  }

  inline component_type sumPairValues(const int iat,
                             const int rangeBegin,
                             const int rangeEnd,
                             const component_type* restrict _pairDistances,
                             component_type* restrict packedPairDistances) const override
  {
    return component_type(0);
  }

  inline void evaluateVdl(const int iat,
                          const int rangeBegin,
                          const int rangeEnd,
                          const component_type* sepArray,
                          component_type* restrict valOut,
                          component_type* restrict gradOut,
                          component_type* restrict laplOut,
                          component_type* restrict packedPairDistances,
                          int* restrict pairIndices) const override
  {
  }

  void logOptimizerStatus(std::ostream& os) override
  {
  }

  bool hasOptimizableOrbitals() { return false; }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    std::cerr << "Third derivative not implemented for ResampledSplineFunctor.\n";
    return SplineFunc.evaluateSpline(r, uFirstDeriv, uSecondDeriv);
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override { return SplineFunc.evaluateSpline(r, uFirstDeriv, uSecondDeriv); }

  inline component_type tally_walker_energies(component_type r) const override { return SplineFunc.evaluateSpline(r); }

  inline component_type tally_walker_energies(component_type r, component_type inv_radius) { return Y = SplineFunc.evaluateSpline(r); }

  bool put(xmlNodePtr cur) override
  {
    bool s = false;
    if (BaseFunc)
      s = BaseFunc->put(cur);
    return s;
  }

  void print(std::ostream& os)
  {
    component_type r = 0;
    for (int i = 0; i < GridCount; i++, r += GridStep)
      os << r << " " << SplineFunc.evaluateSpline(r) << std::endl;
  }

  inline component_type computeValueDerivs(component_type r, component_type inv_radius) { return Y = SplineFunc.evaluateSpline(r, dY, d2Y); }

  void syncVariableIndices(const TunableParamSet& active) override
  {
    if (BaseFunc)
      BaseFunc->syncVariableIndices(active);
  }

  void applyParamValuesExclusive(const TunableParamSet& active) override
  {
    if (BaseFunc)
    {
      BaseFunc->applyParamValuesExclusive(active);
      reset();
    }
  }

  inline component_type f(component_type r) override { return SplineFunc.evaluateSpline(r); }

  inline component_type df(component_type r) override
  {
    component_type uFirstDeriv, uSecondDeriv;
    SplineFunc.evaluateSpline(r, uFirstDeriv, uSecondDeriv);
    return uFirstDeriv;
  }
};

}
#endif
