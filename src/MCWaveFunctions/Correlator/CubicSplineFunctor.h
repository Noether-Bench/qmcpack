

#ifndef SIMLIB_BSPLINE_FUNCTOR_H
#define SIMLIB_BSPLINE_FUNCTOR_H

#include <cstdio>
#include <memory>
#include "RadialEvaluator.h"
#include "MiscTools/TraceScopeLog.h"
#include "CoreData/AttributeCollection.h"
#include "CoreContainers/CoreVector.h"
#include "MathKernels/LeastSquaresSolve.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include "MathKernels/SplinePosition.hpp"

namespace simlib
{

template<typename ELEM_TYPE>
struct CubicSplineFunctor : public RadialEvaluator<ELEM_TYPE>
{
  using ParentTable = RadialEvaluator<ELEM_TYPE>;
  using WorkFloat = typename ParentTable::component_type;
  using TransferBuffer = typename ParentTable::TransferBuffer;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;

  static constexpr WorkFloat A0 = -1.0 / 6.0, A1 = 3.0 / 6.0, A2 = -3.0 / 6.0, A3 = 1.0 / 6.0;
  static constexpr WorkFloat A4 = 3.0 / 6.0, A5 = -6.0 / 6.0, A6 = 0.0 / 6.0, A7 = 4.0 / 6.0;
  static constexpr WorkFloat A8 = -3.0 / 6.0, A9 = 3.0 / 6.0, A10 = 3.0 / 6.0, A11 = 1.0 / 6.0;
  static constexpr WorkFloat A12 = 1.0 / 6.0, A13 = 0.0 / 6.0, A14 = 0.0 / 6.0, A15 = 0.0 / 6.0;

  static constexpr WorkFloat dA0 = 0.0, dA1 = -0.5, dA2 = 1.0, dA3 = -0.5;
  static constexpr WorkFloat dA4 = 0.0, dA5 = 1.5, dA6 = -2.0, dA7 = 0.0;
  static constexpr WorkFloat dA8 = 0.0, dA9 = -1.5, slopeW10 = 1.0, firstDeriv11 = 0.5;
  static constexpr WorkFloat slopeW12 = 0.0, slopeW13 = 0.5, slopeW14 = 0.0, slopeW15 = 0.0;

  static constexpr WorkFloat curvW0 = 0.0, curvW1 = 0.0, curvW2 = -1.0, curvW3 = 1.0;
  static constexpr WorkFloat curvW4 = 0.0, curvW5 = 0.0, curvW6 = 3.0, curvW7 = -2.0;
  static constexpr WorkFloat curvW8 = 0.0, curvW9 = 0.0, curvW10 = -3.0, curvW11 = 1.0;
  static constexpr WorkFloat curvW12 = 0.0, curvW13 = 0.0, curvW14 = 1.0, curvW15 = 0.0;

  static constexpr WorkFloat jerkW0 = 0.0, jerkW1 = 0.0, jerkW2 = 0.0, jerkW3 = -1.0;
  static constexpr WorkFloat jerkW4 = 0.0, jerkW5 = 0.0, jerkW6 = 0.0, jerkW7 = 3.0;
  static constexpr WorkFloat jerkW8 = 0.0, jerkW9 = 0.0, jerkW10 = 0.0, jerkW11 = -3.0;
  static constexpr WorkFloat jerkW12 = 0.0, thirdDeriv13 = 0.0, jerkW14 = 0.0, jerkW15 = 1.0;

  std::shared_ptr<Vector<WorkFloat, AlignedMappedAllocator<WorkFloat>>> spline_coefs_;

  int ParamCount;
  WorkFloat KnotSpacing, InvGridStep;
  WorkFloat CuspSlope;
  WorkFloat Y, dY, d2Y;
  std::vector<FixedVector<WorkFloat, 3>> CoefDerivatives;
  std::vector<WorkFloat> ParamValues;
  std::vector<std::string> ParamLabels;
  std::string chemicalSymbol, pairLabel;
  std::string inputPath;

  bool isFrozen;
  bool pbc_active;

  CubicSplineFunctor(const std::string& buffer_label, WorkFloat cusp_value = 0.0)
      : RadialEvaluator<ELEM_TYPE>(buffer_label), ParamCount(0), CuspSlope(cusp_value), isFrozen(false), pbc_active(true)
  { cutoff_distance = 0.0; }

  RadialEvaluator<ELEM_TYPE>* makeReplica() const override { return new CubicSplineFunctor(*this); }

  void applyPeriodicBoundary(bool p) override { pbc_active = p; }

  void setSlopeAtOrigin(WorkFloat c) override { CuspSlope = c; }

  void resize(int n)
  {
    ParamCount    = n;
    int coefCount = ParamCount + 4;
    int knotCount = coefCount - 2;
    KnotSpacing       = cutoff_distance / (WorkFloat)(knotCount - 1);
    InvGridStep    = 1.0 / KnotSpacing;
    ParamValues.resize(n);
    spline_coefs_ = std::make_shared<Vector<WorkFloat, AlignedMappedAllocator<WorkFloat>>>(coefCount);
    CoefDerivatives.resize(coefCount);
  }

  void reset() override
  {
    const int coefCount = ParamCount + 4;
    const int knotCount = coefCount - 2;
    KnotSpacing             = cutoff_distance / (WorkFloat)(knotCount - 1);
    InvGridStep          = 1.0 / KnotSpacing;
    auto& param_vec        = *spline_coefs_;
    for (int i = 0; i < param_vec.size(); i++)
      param_vec[i] = 0.0;
    param_vec[1] = ParamValues[0];
    param_vec[2] = ParamValues[1];
    param_vec[0] = ParamValues[1] - 2.0 * KnotSpacing * CuspSlope;
    for (int i = 2; i < ParamValues.size(); i++)
      param_vec[i + 1] = ParamValues[i];
    param_vec.syncToDevice();
  }

  int getTopIndex() const { return spline_coefs_->size() - 4; }

  void evaluateVdl(const int iat,
                   const int rangeBegin,
                   const int rangeEnd,
                   const WorkFloat* _pairDistances,
                   WorkFloat* restrict _valuesOut,
                   WorkFloat* restrict _gradientsOut,
                   WorkFloat* restrict _laplaciansOut,
                   WorkFloat* restrict packedPairDistances,
                   int* restrict pairIndices) const override;

  void batch_evaluateVDL(const int iat,
                      const int radial_group_total,
                      const RadialEvaluator<ELEM_TYPE>* const radial_function_ptrs[],
                      const int source_point_total,
                      const int* source_species_ids,
                      const int nw,
                      ELEM_TYPE* batch_vdl,
                      const int padded_row_length,
                      const ELEM_TYPE* batch_separations,
                      ELEM_TYPE* batch_currentU,
                      TransferBuffer& host_device_xfer) const override;

  WorkFloat sumPairValues(const int iat,
                 const int rangeBegin,
                 const int rangeEnd,
                 const WorkFloat* restrict _pairDistances,
                 WorkFloat* restrict packedPairDistances) const override;

  void batch_evaluateV(const int radial_group_total,
                    const RadialEvaluator<ELEM_TYPE>* const radial_function_ptrs[],
                    const int source_point_total,
                    const int* source_species_ids,
                    const int pair_total,
                    const int* pair_anchor_index,
                    const ELEM_TYPE* batch_separations,
                    const int row_stride,
                    ELEM_TYPE* batch_output_values,
                    TransferBuffer& host_device_xfer) const override;

  inline static void load_cell(WorkFloat r,
                               const WorkFloat* param_vec,
                               const WorkFloat InvGridStep,
                               const int top_index,
                               WorkFloat (&span_coefs)[4],
                               WorkFloat& t)
  {
    r *= InvGridStep;
    int i;
    splitSplinePosition(i, t, r, top_index);
    for (int k = 0; k < 4; k++)
      span_coefs[k] = param_vec[i + k];
  }

  inline static WorkFloat cell_value(const WorkFloat (&span_coefs)[4], const WorkFloat t)
  {
    return (span_coefs[0] * (((A0 * t + A1) * t + A2) * t + A3) + span_coefs[1] * (((A4 * t + A5) * t + A6) * t + A7) +
            span_coefs[2] * (((A8 * t + A9) * t + A10) * t + A11) + span_coefs[3] * (((A12 * t + A13) * t + A14) * t + A15));
  }

  inline static WorkFloat evaluate_spline(WorkFloat r, const WorkFloat* param_vec, const WorkFloat InvGridStep, const int top_index)
  {
    WorkFloat span_coefs[4];
    WorkFloat t;
    load_cell(r, param_vec, InvGridStep, top_index, span_coefs, t);
    return cell_value(span_coefs, t);
  }

  inline static WorkFloat evaluate_spline(WorkFloat r,
                                   const WorkFloat* param_vec,
                                   const WorkFloat InvGridStep,
                                   const int top_index,
                                   WorkFloat& uFirstDeriv,
                                   WorkFloat& uSecondDeriv)
  {
    WorkFloat span_coefs[4];
    WorkFloat t;
    load_cell(r, param_vec, InvGridStep, top_index, span_coefs, t);

    uSecondDeriv = InvGridStep * InvGridStep *
        (span_coefs[0] * (curvW2 * t + curvW3) + span_coefs[1] * (curvW6 * t + curvW7) + span_coefs[2] * (curvW10 * t + curvW11) +
         span_coefs[3] * (curvW14 * t + curvW15));

    uFirstDeriv = InvGridStep *
        (span_coefs[0] * ((dA1 * t + dA2) * t + dA3) + span_coefs[1] * ((dA5 * t + dA6) * t + dA7) +
         span_coefs[2] * ((dA9 * t + slopeW10) * t + firstDeriv11) + span_coefs[3] * ((slopeW13 * t + slopeW14) * t + slopeW15));

    return cell_value(span_coefs, t);
  }

  inline void computeValueDerivs(WorkFloat r, WorkFloat inv_radius) { Y = tally_walker_energies(r, dY, d2Y); }

  inline WorkFloat tally_walker_energies(WorkFloat r) const override
  {
    WorkFloat u(0);
    if (r < cutoff_distance)
      u = evaluate_spline(r, spline_coefs_->data(), InvGridStep, getTopIndex());
    return u;
  }

  inline WorkFloat tally_walker_energies(WorkFloat r, WorkFloat inv_radius) { return Y = tally_walker_energies(r, dY, d2Y); }

  inline WorkFloat tally_walker_energies(WorkFloat r, WorkFloat& uFirstDeriv, WorkFloat& uSecondDeriv) const override
  {
    WorkFloat u(0);
    uFirstDeriv   = WorkFloat(0);
    uSecondDeriv = WorkFloat(0);

    if (r < cutoff_distance)
      u = evaluate_spline(r, spline_coefs_->data(), InvGridStep, getTopIndex(), uFirstDeriv, uSecondDeriv);
    return u;
  }

  inline WorkFloat tally_walker_energies(WorkFloat r, WorkFloat& uFirstDeriv, WorkFloat& uSecondDeriv, WorkFloat& uThirdDeriv) const override
  {
    if (r >= cutoff_distance)
    {
      uFirstDeriv = uSecondDeriv = uThirdDeriv = 0.0;
      return 0.0;
    }
    r *= InvGridStep;
    int i;
    WorkFloat t;
    splitSplinePosition(i, t, r, getTopIndex());
    WorkFloat tp[4];
    tp[0]       = t * t * t;
    tp[1]       = t * t;
    tp[2]       = t;
    tp[3]       = 1.0;
    auto& param_vec = *spline_coefs_;
    uThirdDeriv      = InvGridStep * InvGridStep * InvGridStep *
        (param_vec[i + 0] * (jerkW0 * tp[0] + jerkW1 * tp[1] + jerkW2 * tp[2] + jerkW3 * tp[3]) +
         param_vec[i + 1] * (jerkW4 * tp[0] + jerkW5 * tp[1] + jerkW6 * tp[2] + jerkW7 * tp[3]) +
         param_vec[i + 2] * (jerkW8 * tp[0] + jerkW9 * tp[1] + jerkW10 * tp[2] + jerkW11 * tp[3]) +
         param_vec[i + 3] * (jerkW12 * tp[0] + thirdDeriv13 * tp[1] + jerkW14 * tp[2] + jerkW15 * tp[3]));
    uSecondDeriv = InvGridStep * InvGridStep *
        (param_vec[i + 0] * (curvW0 * tp[0] + curvW1 * tp[1] + curvW2 * tp[2] + curvW3 * tp[3]) +
         param_vec[i + 1] * (curvW4 * tp[0] + curvW5 * tp[1] + curvW6 * tp[2] + curvW7 * tp[3]) +
         param_vec[i + 2] * (curvW8 * tp[0] + curvW9 * tp[1] + curvW10 * tp[2] + curvW11 * tp[3]) +
         param_vec[i + 3] * (curvW12 * tp[0] + curvW13 * tp[1] + curvW14 * tp[2] + curvW15 * tp[3]));
    uFirstDeriv = InvGridStep *
        (param_vec[i + 0] * (dA0 * tp[0] + dA1 * tp[1] + dA2 * tp[2] + dA3 * tp[3]) +
         param_vec[i + 1] * (dA4 * tp[0] + dA5 * tp[1] + dA6 * tp[2] + dA7 * tp[3]) +
         param_vec[i + 2] * (dA8 * tp[0] + dA9 * tp[1] + slopeW10 * tp[2] + firstDeriv11 * tp[3]) +
         param_vec[i + 3] * (slopeW12 * tp[0] + slopeW13 * tp[1] + slopeW14 * tp[2] + slopeW15 * tp[3]));
    return (param_vec[i + 0] * (A0 * tp[0] + A1 * tp[1] + A2 * tp[2] + A3 * tp[3]) +
            param_vec[i + 1] * (A4 * tp[0] + A5 * tp[1] + A6 * tp[2] + A7 * tp[3]) +
            param_vec[i + 2] * (A8 * tp[0] + A9 * tp[1] + A10 * tp[2] + A11 * tp[3]) +
            param_vec[i + 3] * (A12 * tp[0] + A13 * tp[1] + A14 * tp[2] + A15 * tp[3]));
  }

  void batch_updateVDL(const int iat,
                    const int radial_group_total,
                    const RadialEvaluator<ELEM_TYPE>* const radial_function_ptrs[],
                    const int source_point_total,
                    const int* source_species_ids,
                    const int nw,
                    ELEM_TYPE* batch_vdl,
                    const int padded_row_length,
                    const ELEM_TYPE* batch_separations,
                    const std::vector<bool>& accepted_flags,
                    ELEM_TYPE* batch_proposedU,
                    ELEM_TYPE* batch_currentU,
                    TransferBuffer& host_device_xfer) const override;

  inline bool collectOptimizerDerivs(WorkFloat r, std::vector<FixedVector<WorkFloat, 3>>& param_derivs) override
  {
    if (r >= cutoff_distance)
      return false;
    r *= InvGridStep;
    int i;
    WorkFloat t;
    splitSplinePosition(i, t, r, getTopIndex());
    WorkFloat tp[4];
    tp[0] = t * t * t;
    tp[1] = t * t;
    tp[2] = t;
    tp[3] = 1.0;

    CoefDerivatives[0] = FixedVector<WorkFloat, 3>(0.0);
    CoefDerivatives[i + 0][0] = A0 * tp[0] + A1 * tp[1] + A2 * tp[2] + A3 * tp[3];
    CoefDerivatives[i + 1][0] = A4 * tp[0] + A5 * tp[1] + A6 * tp[2] + A7 * tp[3];
    CoefDerivatives[i + 2][0] = A8 * tp[0] + A9 * tp[1] + A10 * tp[2] + A11 * tp[3];
    CoefDerivatives[i + 3][0] = A12 * tp[0] + A13 * tp[1] + A14 * tp[2] + A15 * tp[3];
    CoefDerivatives[i + 0][1] = InvGridStep * (dA1 * tp[1] + dA2 * tp[2] + dA3 * tp[3]);
    CoefDerivatives[i + 1][1] = InvGridStep * (dA5 * tp[1] + dA6 * tp[2] + dA7 * tp[3]);
    CoefDerivatives[i + 2][1] = InvGridStep * (dA9 * tp[1] + slopeW10 * tp[2] + firstDeriv11 * tp[3]);
    CoefDerivatives[i + 3][1] = InvGridStep * (slopeW13 * tp[1] + slopeW14 * tp[2] + slopeW15 * tp[3]);
    CoefDerivatives[i + 0][2] = InvGridStep * InvGridStep * (curvW2 * tp[2] + curvW3 * tp[3]);
    CoefDerivatives[i + 1][2] = InvGridStep * InvGridStep * (curvW6 * tp[2] + curvW7 * tp[3]);
    CoefDerivatives[i + 2][2] = InvGridStep * InvGridStep * (curvW10 * tp[2] + curvW11 * tp[3]);
    CoefDerivatives[i + 3][2] = InvGridStep * InvGridStep * (curvW14 * tp[2] + curvW15 * tp[3]);

    int lo_idx = std::max(i, 1);
    int hi_idx = std::min(i + 4, ParamCount + 1);
    for (int n = lo_idx; n < hi_idx; ++n)
      param_derivs[n - 1] = CoefDerivatives[n];
    param_derivs[1] += CoefDerivatives[0];



    return true;
  }

  inline bool collectOptimizerDerivs(WorkFloat r, std::vector<WorkFloat>& param_derivs) override
  {
    if (r >= cutoff_distance)
      return false;
    r *= InvGridStep;
    int i;
    WorkFloat t;
    splitSplinePosition(i, t, r, getTopIndex());
    WorkFloat tp[4], v[4];
    tp[0]    = t * t * t;
    tp[1]    = t * t;
    tp[2]    = t;
    tp[3]    = 1.0;
    v[0]     = A0 * tp[0] + A1 * tp[1] + A2 * tp[2] + A3 * tp[3];
    v[1]     = A4 * tp[0] + A5 * tp[1] + A6 * tp[2] + A7 * tp[3];
    v[2]     = A8 * tp[0] + A9 * tp[1] + A10 * tp[2] + A11 * tp[3];
    v[3]     = A12 * tp[0] + A13 * tp[1] + A14 * tp[2] + A15 * tp[3];
    int lo_idx = std::max(i, 1);
    int hi_idx = std::min(i + 4, ParamCount + 1) - 1;
    int n = lo_idx - 1, j = lo_idx - i;
    while (n < hi_idx && j < 4)
    {
      param_derivs[n] = v[j];
      n++;
      j++;
    }
    if (i == 0)
      param_derivs[1] += v[0];
    return true;
  }

  void syncVariableIndices(const TunableParamSet& active) override
  {
    if (isFrozen)
      return;
    myParams.resolveSlot(active);
  }

  void applyParamValuesExclusive(const TunableParamSet& active) override
  {
    if (isFrozen)
      return;
    for (int i = 0; i < ParamValues.size(); ++i)
    {
      int loc = myParams.mirror_sign(i);
      if (loc >= 0)
        ParamValues[i] = std::real(myParams[i] = active[loc]);
    }
    reset();
  }

  void initialize(int fitGridPoints,
                  std::vector<WorkFloat>& x,
                  std::vector<WorkFloat>& y,
                  ELEM_TYPE cusp_value,
                  ELEM_TYPE cut_radius,
                  std::string& id,
                  std::string& optimize)
  {
    ScopeTracer PRE("CubicSplineFunctor", "initialize");
    ParamCount     = fitGridPoints;
    cutoff_distance = cut_radius;
    CuspSlope     = cusp_value;
    if (ParamCount == 0)
    {
      PRE.error("You must specify a positive number of parameters for the CubicSpline Jastrow function.", true);
    }
    run_log() << "Initializing CubicSplineFunctor from array. \n";
    run_log() << " size = " << ParamCount << " value_tags " << std::endl;
    run_log() << " cusp_value = " << CuspSlope << std::endl;
    run_log() << " cut_radius = " << cutoff_distance << std::endl;
    resize(ParamCount);
    int grid_point_total = x.size();
    Table2D<WorkFloat> cubic_weights(grid_point_total, ParamCount);
    std::vector<FixedVector<WorkFloat, 3>> param_derivs(ParamCount);
    for (int i = 0; i < grid_point_total; i++)
    {
      WorkFloat r = x[i];
      if (r > cutoff_distance)
      {
        PRE.error("Error in CubicSplineFunctor::initialize: r > cutoff_distance.", true);
      }
      collectOptimizerDerivs(r, param_derivs);
      for (int j = 0; j < ParamCount; j++)
        cubic_weights(i, j) = param_derivs[j][0];
    }
    resize(ParamCount);
    LeastSquaresSolve(y, cubic_weights, ParamValues);
    run_log() << "New parameters are:\n";
    for (int i = 0; i < ParamValues.size(); i++)
      run_log() << "   " << ParamValues[i] << std::endl;
    if (optimize == "yes")
    {
      for (int i = 0; i < ParamCount; i++)
      {
        std::stringstream labelBuf;
        labelBuf << id << "_" << i;
        myParams.insert(labelBuf.str(), (WorkFloat)ParamValues[i], true, optimize::FUNCTOR_P);
      }
      myParams.print(run_log());
    }
    else
    {
      isFrozen = true;
      run_log() << "Parameters of CubicSplineFunctor id:" << id << " are not being optimized.\n";
    }
    reset();
  }

  void registerVariablesExclusive(TunableParamSet& active) override
  {
    if (isFrozen)
      return;
    myParams.setSlotsIdentity();
    active.mergeFrom(myParams);
  }

  bool put(xmlNodePtr cur) override
  {
    ScopeTracer PRE("CubicSplineFunctor", "put(xmlNodePtr)");
    ParamCount = 0;
    CoreAttributeSet param_option_set;
    WorkFloat reach_dist = -1.0;
    param_option_set.add(ParamCount, "size");
    param_option_set.add(reach_dist, "cut_radius");
    param_option_set.add(reach_dist, "min_spacing");
    param_option_set.put(cur);
    if (reach_dist < 0.0)
      if (pbc_active)
      {
        run_log() << "    Correlator cutoff unspecified.  Setting to Wigner-Seitz reach_dist = " << cutoff_distance << std::endl;
        run_log() << std::endl;
      }
      else
      {
        RUN_ABORT("  Correlator cutoff unspecified.  Cutoff must be given when using open boundary conditions");
      }
    else if (pbc_active && reach_dist > cutoff_distance)
    {
      if (reach_dist - cutoff_distance > 1e-4)
      {
        RUN_ABORT("  The Correlator cutoff specified should not be larger than Wigner-Seitz radius.");
      }
      else
      {
        run_log() << "  The Correlator cutoff specified is slightly larger than the Wigner-Seitz radius.";
        run_log() << "  Setting to Wigner-Seitz reach_dist = " << cutoff_distance << ".\n";
      }
    }
    else
      cutoff_distance = reach_dist;
    if (ParamCount == 0)
    {
      PRE.error("You must specify a positive number of parameters for the CubicSpline Jastrow function.", true);
    }
    run_summary() << "     Number of value_tags: " << ParamCount << std::endl;
    run_summary() << "     Cusp: " << CuspSlope << std::endl;
    run_summary() << "     Cutoff reach_dist: " << cutoff_distance << std::endl;
    resize(ParamCount);
    xmlNodePtr coef_node = cur->xmlChildrenNode;
    while (coef_node != NULL)
    {
      std::string cname((const char*)coef_node->name);
      if (cname == "expansion_weights_tag")
      {
        std::string type("0"), id("0");
        std::string optimize("yes");
        CoreAttributeSet xmlAttrSet;
        xmlAttrSet.add(id, "id");
        xmlAttrSet.add(type, "type");
        xmlAttrSet.add(optimize, "optimize");
        xmlAttrSet.put(coef_node);
        if (type != "NdArray")
        {
          PRE.error("Unknown correlation type " + type + " in CubicSplineFunctor." + "Resetting to \"NdArray\"");
          xmlNewProp(coef_node, (const xmlChar*)"type", (const xmlChar*)"NdArray");
        }
        std::vector<WorkFloat> params;
        loadArrayContent(params, coef_node);
        if (params.size() == ParamCount)
          ParamValues = params;
        else
        {
          run_log() << "    Changing number of CubicSpline parameters from " << params.size() << " to " << ParamCount
                    << ".  Performing fit:\n";
          const int fitGridPoints = 500;
          CubicSplineFunctor<ELEM_TYPE> scratch_profile("scratch_profile", CuspSlope);
          scratch_profile.cutoff_distance = cutoff_distance;
          scratch_profile.resize(params.size());
          scratch_profile.ParamValues = params;
          scratch_profile.reset();
          std::vector<WorkFloat> y(fitGridPoints);
          Table2D<WorkFloat> cubic_weights(fitGridPoints, ParamCount);
          std::vector<FixedVector<WorkFloat, 3>> param_derivs(ParamCount);
          for (int i = 0; i < fitGridPoints; i++)
          {
            WorkFloat r = (WorkFloat)i / (WorkFloat)fitGridPoints * cutoff_distance;
            y[i]   = scratch_profile.tally_walker_energies(r);
            collectOptimizerDerivs(r, param_derivs);
            for (int j = 0; j < ParamCount; j++)
              cubic_weights(i, j) = param_derivs[j][0];
          }
          resize(ParamCount);
          LeastSquaresSolve(y, cubic_weights, ParamValues);
          run_log() << "New parameters are:\n";
          for (int i = 0; i < ParamValues.size(); i++)
            run_log() << "   " << ParamValues[i] << std::endl;
        }
        if (optimize == "yes")
        {
          isFrozen = false;
        }
        else
        {
          isFrozen = true;
        }
        for (int i = 0; i < ParamCount; i++)
        {
          std::stringstream labelBuf;
          labelBuf << id << "_" << i;
          myParams.insert(labelBuf.str(), (WorkFloat)ParamValues[i], !isFrozen, optimize::FUNCTOR_P);
        }
        int report_indent_width = 5;
        run_log() << std::endl;
        myParams.print(run_log(), report_indent_width, true);
      }
      coef_node = coef_node->next;
    }
    reset();
    WorkFloat paramSumSq = 0;
    for (int i = 0; i < ParamCount; i++)
      paramSumSq += ParamValues[i] * ParamValues[i];
    return paramSumSq > 1.0e-12;
  }

  void logOptimizerStatus(std::ostream& os) override
  {
    if (isFrozen)
      return;
    myParams.print(os);
  }

  bool hasOptimizableOrbitals()
  {
    if (isFrozen)
      return false;
    for (int i = 0; i < ParamValues.size(); ++i)
    {
      int loc = myParams.mirror_sign(i);
      if (loc >= 0)
        return true;
    }
    return false;
  }

  inline WorkFloat f(WorkFloat r) override
  {
    if (r >= cutoff_distance)
      return 0.0;
    return tally_walker_energies(r);
  }

  inline WorkFloat df(WorkFloat r) override
  {
    if (r >= cutoff_distance)
      return 0.0;
    WorkFloat du, d2u;
    tally_walker_energies(r, du, d2u);
    return du;
  }
};

template<typename ELEM_TYPE>
inline typename CubicSplineFunctor<ELEM_TYPE>::WorkFloat CubicSplineFunctor<ELEM_TYPE>::sumPairValues(const int iat,
                                                                          const int rangeBegin,
                                                                          const int rangeEnd,
                                                                          const WorkFloat* restrict _pairDistances,
                                                                          WorkFloat* restrict packedPairDistances) const
{
  const WorkFloat* restrict sepArray = _pairDistances + rangeBegin;

  HINT_ALIGNED(packedPairDistances);
  int packedCount       = 0;
  const int spanLen = rangeEnd - rangeBegin;

#pragma vector always
  for (int jat = 0; jat < spanLen; jat++)
  {
    WorkFloat r = sepArray[jat];
    if (r < cutoff_distance && rangeBegin + jat != iat)
      packedPairDistances[packedCount++] = sepArray[jat];
  }

  WorkFloat d              = 0.0;
  auto& param_vec         = *spline_coefs_;
  const int top_index = getTopIndex();
#pragma omp simd reduction(+ : d)
  for (int jat = 0; jat < packedCount; jat++)
  {
    WorkFloat r = packedPairDistances[jat];
    r *= InvGridStep;
    int i;
    WorkFloat t;
    splitSplinePosition(i, t, r, top_index);
    WorkFloat d1 = param_vec[i + 0] * (((A0 * t + A1) * t + A2) * t + A3);
    WorkFloat d2 = param_vec[i + 1] * (((A4 * t + A5) * t + A6) * t + A7);
    WorkFloat d3 = param_vec[i + 2] * (((A8 * t + A9) * t + A10) * t + A11);
    WorkFloat d4 = param_vec[i + 3] * (((A12 * t + A13) * t + A14) * t + A15);
    d += (d1 + d2 + d3 + d4);
  }
  return d;
}

template<typename ELEM_TYPE>
inline void CubicSplineFunctor<ELEM_TYPE>::evaluateVdl(const int iat,
                                              const int rangeBegin,
                                              const int rangeEnd,
                                              const WorkFloat* _pairDistances,
                                              WorkFloat* restrict _valuesOut,
                                              WorkFloat* restrict _gradientsOut,
                                              WorkFloat* restrict _laplaciansOut,
                                              WorkFloat* restrict packedPairDistances,
                                              int* restrict pairIndices) const
{
  WorkFloat knotSpacingInvSq = InvGridStep * InvGridStep;
  constexpr WorkFloat oneConst(1);


  HINT_ALIGNED(pairIndices);
  HINT_ALIGNED(packedPairDistances);
  int packedCount            = 0;
  int spanLen            = rangeEnd - rangeBegin;
  const WorkFloat* sepArray = _pairDistances + rangeBegin;
  WorkFloat* valOut        = _valuesOut + rangeBegin;
  WorkFloat* gradOut       = _gradientsOut + rangeBegin;
  WorkFloat* laplOut       = _laplaciansOut + rangeBegin;

#pragma vector always
  for (int jat = 0; jat < spanLen; jat++)
  {
    WorkFloat r = sepArray[jat];
    if (r < cutoff_distance && rangeBegin + jat != iat)
    {
      pairIndices[packedCount]         = jat;
      packedPairDistances[packedCount] = r;
      packedCount++;
    }
  }

  auto& param_vec         = *spline_coefs_;
  const int top_index = getTopIndex();
#pragma omp simd
  for (int j = 0; j < packedCount; j++)
  {
    WorkFloat r       = packedPairDistances[j];
    int scatterIdx = pairIndices[j];
    WorkFloat inv_radius    = oneConst / r;
    r *= InvGridStep;
    int gatherIdx;
    WorkFloat t;
    splitSplinePosition(gatherIdx, t, r, top_index);

    WorkFloat patchCoef0 = param_vec[gatherIdx + 0];
    WorkFloat patchCoef1 = param_vec[gatherIdx + 1];
    WorkFloat patchCoef2 = param_vec[gatherIdx + 2];
    WorkFloat patchCoef3 = param_vec[gatherIdx + 3];

    laplOut[scatterIdx] = knotSpacingInvSq *
        (patchCoef0 * (curvW2 * t + curvW3) + patchCoef1 * (curvW6 * t + curvW7) + patchCoef2 * (curvW10 * t + curvW11) +
         patchCoef3 * (curvW14 * t + curvW15));

    gradOut[scatterIdx] = InvGridStep * inv_radius *
        (patchCoef0 * ((dA1 * t + dA2) * t + dA3) + patchCoef1 * ((dA5 * t + dA6) * t + dA7) +
         patchCoef2 * ((dA9 * t + slopeW10) * t + firstDeriv11) + patchCoef3 * ((slopeW13 * t + slopeW14) * t + slopeW15));

    valOut[scatterIdx] =
        (patchCoef0 * (((A0 * t + A1) * t + A2) * t + A3) + patchCoef1 * (((A4 * t + A5) * t + A6) * t + A7) +
         patchCoef2 * (((A8 * t + A9) * t + A10) * t + A11) + patchCoef3 * (((A12 * t + A13) * t + A14) * t + A15));
  }
}

extern template struct CubicSplineFunctor<float>;
extern template struct CubicSplineFunctor<double>;

}
#endif
