

#ifndef SIMLIB_RATIONALFUNCTORS_H
#define SIMLIB_RATIONALFUNCTORS_H
#include "RadialEvaluator.h"
#include "CoreData/AttributeCollection.h"
#include <cmath>
#include "CoreContainers/FixedVector.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"


namespace simlib
{
template<class T>
struct RationalFunctor : public RadialEvaluator<T>
{
  using ParentTable      = RadialEvaluator<T>;
  using component_type = typename ParentTable::component_type;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;
  bool Tunable_A;
  bool Tunable_B;
  component_type A;
  component_type B0;
  component_type ScaleFactor;
  component_type B;
  component_type AB;
  component_type B2;
  component_type AsymptoteValue;
  std::string TAG_A;
  std::string TAG_B;

  RationalFunctor(const std::string& buffer_label)
      : RadialEvaluator<T>(buffer_label), Tunable_A(false), Tunable_B(true), A(1.0), B0(1.0), ScaleFactor(1.0), TAG_A("0"), TAG_B("0")
  { reset(); }

  void setSlopeAtOrigin(component_type cusp_value) override
  {
    A     = cusp_value;
    Tunable_A = false;
    reset();
  }

  RadialEvaluator<T>* makeReplica() const override { return new RationalFunctor(*this); }

  void reset() override
  {
    cutoff_distance = 1.0e4;
    B      = B0 * ScaleFactor;
    AB     = A * B;
    B2     = 2.0 * B;
    AsymptoteValue = A / B;
  }

  inline component_type tally_walker_energies(component_type r) const override { return A * r / (1.0 + B * r) - AsymptoteValue; }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override
  {
    component_type u = 1.0 / (1.0 + B * r);
    uFirstDeriv        = A * u * u;
    uSecondDeriv      = -B2 * uFirstDeriv * u;
    return A * u * r - AsymptoteValue;
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    component_type u = 1.0 / (1.0 + B * r);
    uFirstDeriv        = A * u * u;
    uSecondDeriv      = -B2 * uFirstDeriv * u;
    uThirdDeriv      = -3.0 * B * uSecondDeriv * u;
    return A * u * r - AsymptoteValue;
  }

  inline component_type sumPairValues(const int iat,
                             const int rangeBegin,
                             const int rangeEnd,
                             const component_type* restrict _pairDistances,
                             component_type* restrict packedPairDistances) const override
  {
    component_type sum(0);
    for (int idx = rangeBegin; idx < rangeEnd; idx++)
      if (idx != iat)
        sum += tally_walker_energies(_pairDistances[idx]);
    return sum;
  }

  void batch_evaluateV(const int radial_group_total,
                    const RadialEvaluator<T>* const radial_function_ptrs[],
                    const int source_point_total,
                    const int* source_species_ids,
                    const int pair_total,
                    const int* pair_anchor_index,
                    const T* batch_separations,
                    const int row_stride,
                    T* batch_output_values,
                    Vector<char, PageLockedMappedAllocator<char>>& host_device_xfer) const override
  {
    for (int ip = 0; ip < pair_total; ip++)
    {
      batch_output_values[ip] = 0;
      for (int j = 0; j < source_point_total; j++)
      {
        const int ig = source_species_ids[j];
        auto& radial_fn(*radial_function_ptrs[ig]);
        if (j != pair_anchor_index[ip])
          batch_output_values[ip] -= radial_fn.tally_walker_energies(batch_separations[ip * row_stride + j]);
      }
    }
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
    for (int idx = rangeBegin; idx < rangeEnd; idx++)
    {
      valOut[idx] = tally_walker_energies(sepArray[idx], gradOut[idx], laplOut[idx]);
      gradOut[idx] /= sepArray[idx];
    }
    if (iat >= rangeBegin && iat < rangeEnd)
      valOut[iat] = gradOut[iat] = laplOut[iat] = component_type(0);
  }

  inline component_type f(component_type r) override { return tally_walker_energies(r) - AsymptoteValue; }

  inline component_type df(component_type r) override
  {
    component_type uFirstDeriv, uSecondDeriv;
    component_type res = tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
    return uFirstDeriv;
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<FixedVector<component_type, 3>>& param_derivs) override
  {
    int i       = 0;
    component_type u = 1.0 / (1.0 + B * r);
    if (Tunable_A)
    {
      param_derivs[i][0] = r * u - 1 / B;
      param_derivs[i][1] = u * u;
      param_derivs[i][2] = -B2 * u * u * u;
      ++i;
    }
    if (Tunable_B)
    {
      param_derivs[i][0] = -A * r * r * u * u + AsymptoteValue / B;
      param_derivs[i][1] = -2.0 * A * r * u * u * u;
      param_derivs[i][2] = 2.0 * A * (B2 * r - 1) * u * u * u * u;
    }
    return true;
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs) override
  {
    int i       = 0;
    component_type u = 1.0 / (1.0 + B * r);
    if (Tunable_A)
    {
      param_derivs[i] = r * u - 1 / B;
      ++i;
    }
    if (Tunable_B)
    {
      param_derivs[i] = -A * r * r * u * u + AsymptoteValue / B;
    }
    return true;
  }

  bool put(xmlNodePtr cur) override
  {
    component_type AParsed(A), BParsed(B0);
    cur = cur->xmlChildrenNode;
    while (cur != NULL)
    {
      std::string cname((const char*)(cur->name));
      if (cname == "var")
      {
        std::string param_id("0");
        std::string power_attr("B");
        CoreAttributeSet param_option_set;
        param_option_set.add(param_id, "id");
        param_option_set.add(power_attr, "name");
        param_option_set.put(cur);
        if (power_attr == "A")
        {
          TAG_A = param_id;
          loadArrayContent(AParsed, cur);
          Tunable_A = true;
        }
        else if (power_attr == "B")
        {
          TAG_B = param_id;
          loadArrayContent(BParsed, cur);
          Tunable_B = true;
        }
      }
      cur = cur->next;
    }
    A  = AParsed;
    B0 = BParsed;
    reset();
    myParams.clear();
    if (Tunable_A)
      myParams.insert(TAG_A, A, Tunable_A, optimize::FUNCTOR_P);
    if (Tunable_B)
      myParams.insert(TAG_B, B0, Tunable_B, optimize::GENERIC_P);
    int report_indent_width = 5;
    run_log() << std::endl;
    myParams.print(run_log(), report_indent_width, true);
    return true;
  }

  void registerVariablesExclusive(TunableParamSet& active) override { active.mergeFrom(myParams); }

  void syncVariableIndices(const TunableParamSet& active) override { myParams.resolveSlot(active); }

  void applyParamValuesExclusive(const TunableParamSet& active) override
  {
    if (myParams.size())
    {
      int ia = myParams.mirror_sign(0);
      if (ia > -1)
      {
        int i = 0;
        if (Tunable_A)
          A = std::real(myParams[i++] = active[ia++]);
        if (Tunable_B)
          B0 = std::real(myParams[i] = active[ia]);
      }
      reset();
    }
  }
};


template<class T>
struct Rational2ndOrderFunctor : public RadialEvaluator<T>
{
  using ParentTable      = RadialEvaluator<T>;
  using component_type = typename ParentTable::component_type;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;
  component_type A, B, C, C2;
  bool Tunable_A, Tunable_B, Tunable_C;
  std::string TAG_A;
  std::string TAG_B;
  std::string TAG_C;

  Rational2ndOrderFunctor(const std::string& buffer_label, component_type a = 1.0, component_type b = 1.0, component_type c = 1.0)
      : RadialEvaluator<T>(buffer_label), A(a), B(b), C(c), TAG_A("0"), TAG_B("0"), TAG_C("0")
  { reset(); }

  RadialEvaluator<T>* makeReplica() const override { return new Rational2ndOrderFunctor(*this); }

  void reset() override
  {
    cutoff_distance = 1.0e4;
    C2            = 2.0 * C;
  }

  inline component_type tally_walker_energies(component_type r) const override
  {
    component_type u = 1.0 / (1.0 + B * r);
    component_type v = A * r + C * r * r;
    return u * v;
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override
  {
    component_type u = 1.0 / (1.0 + B * r);
    component_type v = A * r + C * r * r;
    component_type w = A + C2 * r;
    uFirstDeriv        = u * (w - B * u * v);
    uSecondDeriv      = 2.0 * u * u * u * (C - B * A);
    return u * v;
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    component_type u = 1.0 / (1.0 + B * r);
    component_type v = A * r + C * r * r;
    component_type w = A + C2 * r;
    uFirstDeriv        = u * (w - B * u * v);
    uSecondDeriv      = 2.0 * u * u * u * (C - B * A);
    std::cerr << "Third derivative not imlemented for Pade functor.\n";
    return u * v;
  }

  inline component_type sumPairValues(const int iat,
                             const int rangeBegin,
                             const int rangeEnd,
                             const component_type* restrict _pairDistances,
                             component_type* restrict packedPairDistances) const override
  {
    component_type sum(0);
    for (int idx = rangeBegin; idx < rangeEnd; idx++)
      if (idx != iat)
        sum += tally_walker_energies(_pairDistances[idx]);
    return sum;
  }

  void batch_evaluateV(const int radial_group_total,
                    const RadialEvaluator<T>* const radial_function_ptrs[],
                    const int source_point_total,
                    const int* source_species_ids,
                    const int pair_total,
                    const int* pair_anchor_index,
                    const T* batch_separations,
                    const int row_stride,
                    T* batch_output_values,
                    Vector<char, PageLockedMappedAllocator<char>>& host_device_xfer) const override
  {
    for (int ip = 0; ip < pair_total; ip++)
    {
      batch_output_values[ip] = 0;
      for (int j = 0; j < source_point_total; j++)
      {
        const int ig = source_species_ids[j];
        auto& radial_fn(*radial_function_ptrs[ig]);
        if (j != pair_anchor_index[ip])
          batch_output_values[ip] -= radial_fn.tally_walker_energies(batch_separations[ip * row_stride + j]);
      }
    }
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
    for (int idx = rangeBegin; idx < rangeEnd; idx++)
    {
      valOut[idx] = tally_walker_energies(sepArray[idx], gradOut[idx], laplOut[idx]);
      gradOut[idx] /= sepArray[idx];
    }
    if (iat >= rangeBegin && iat < rangeEnd)
      valOut[iat] = gradOut[iat] = laplOut[iat] = component_type(0);
  }

  component_type f(component_type r) override { return tally_walker_energies(r); }

  component_type df(component_type r) override
  {
    component_type uFirstDeriv, uSecondDeriv;
    component_type res = tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
    return uFirstDeriv;
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<FixedVector<component_type, 3>>& param_derivs) override
  {
    component_type u  = 1.0 / (1.0 + B * r);
    component_type u2 = u * u;
    component_type u3 = u * u * u;
    component_type u4 = u * u * u * u;
    int i        = 0;
    if (Tunable_A)
    {
      param_derivs[i][0] = r * u;
      param_derivs[i][1] = u2;
      param_derivs[i][2] = -2.0 * B * u3;
      i++;
    }

    if (Tunable_B)
    {
      param_derivs[i][0] = -r * r * (A + C * r) * u2;
      param_derivs[i][1] = -r * (2.0 * A + C * r * (3.0 + B * r)) * u3;
      param_derivs[i][2] = -2.0 * u4 * (A - 2.0 * A * B * r + 3.0 * C * r);
      i++;
    }

    if (Tunable_C)
    {
      param_derivs[i][0] = r * r * u;
      param_derivs[i][1] = r * (2.0 + B * r) * u2;
      param_derivs[i][2] = 2.0 * u3;
      i++;
    }
    return true;
  }


  inline bool collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs) override
  {
    component_type u = 1.0 / (1.0 + B * r);
    int i       = 0;
    if (Tunable_A)
    {
      param_derivs[i] = r * u;
      i++;
    }
    if (Tunable_B)
    {
      param_derivs[i] = -r * r * (A + C * r) * u * u;
      i++;
    }
    if (Tunable_C)
    {
      param_derivs[i] = r * r * u;
      i++;
    }
    return true;
  }


  bool put(xmlNodePtr cur) override
  {
    component_type AParsed, BParsed, coef_buffer;
    xmlNodePtr subtree_node = cur->xmlChildrenNode;
    bool updatedFlag    = false;
    while (subtree_node != NULL)
    {
      std::string cname((const char*)(subtree_node->name));
      if (cname == "run_option")
      {
        throw std::runtime_error(
            "Keyword 'run_option' has been replaced by 'var' in the 'jastrow_term' of pade2 Correlator!");
      }
      else if (cname == "var" || cname == "Var")
      {
        std::string optimize_switch("yes");
        std::string param_id("0");
        std::string power_attr("B");
        CoreAttributeSet param_option_set;
        param_option_set.add(param_id, "id");
        param_option_set.add(power_attr, "name");
        param_option_set.add(optimize_switch, "optimize");
        param_option_set.put(subtree_node);
        if (power_attr == "A")
        {
          TAG_A  = param_id;
          Tunable_A = (optimize_switch != "no");
          loadArrayContent(AParsed, subtree_node);
          updatedFlag = true;
        }
        else if (power_attr == "B")
        {
          TAG_B  = param_id;
          Tunable_B = (optimize_switch != "no");
          loadArrayContent(BParsed, subtree_node);
          updatedFlag = true;
        }
        else if (power_attr == "C")
        {
          TAG_C  = param_id;
          Tunable_C = (optimize_switch != "no");
          loadArrayContent(coef_buffer, subtree_node);
          updatedFlag = true;
        }
      }
      subtree_node = subtree_node->next;
    }
    if (updatedFlag)
    {
      A = AParsed;
      B = BParsed;
      C = coef_buffer;
      reset();
      myParams.clear();
      if (Tunable_A)
        myParams.insert(TAG_A, A, true, optimize::FUNCTOR_P);
      if (Tunable_B)
        myParams.insert(TAG_B, B, true, optimize::GENERIC_P);
      if (Tunable_C)
        myParams.insert(TAG_C, C, true, optimize::FUNCTOR_P);
    }
    int report_indent_width = 5;
    run_log() << std::endl;
    myParams.print(run_log(), report_indent_width, true);

    return true;
  }

  void registerVariablesExclusive(TunableParamSet& active) override { active.mergeFrom(myParams); }

  void syncVariableIndices(const TunableParamSet& active) override { myParams.resolveSlot(active); }
  void applyParamValuesExclusive(const TunableParamSet& active) override
  {
    int i = 0;
    if (TAG_A != "0")
    {
      int ia = myParams.mirror_sign(i);
      if (ia > -1)
        A = std::real(myParams[i] = active[ia]);
      i++;
    }
    if (TAG_B != "0")
    {
      int ib = myParams.mirror_sign(i);
      if (ib > -1)
        B = std::real(myParams[i] = active[ib]);
      i++;
    }
    if (TAG_C != "0")
    {
      int ic = myParams.mirror_sign(i);
      if (ic > -1)
        C = std::real(myParams[i] = active[ic]);
      i++;
    }
    C2 = 2.0 * C;
  }
};

template<class T>
struct RationalTwo2ndOrderFunctor : public RadialEvaluator<T>
{
  using ParentTable      = RadialEvaluator<T>;
  using component_type = typename ParentTable::component_type;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;
  component_type A, B, C, D;
  bool Tunable_A, Tunable_B, Tunable_C, Tunable_D;
  std::string TAG_A;
  std::string TAG_B;
  std::string TAG_C;
  std::string TAG_D;

  RationalTwo2ndOrderFunctor(component_type a = 1.0, component_type b = 1.0, component_type c = 1.0, component_type d = 1.0)
      : A(a),
        B(b),
        C(c),
        D(d),
        Tunable_A(false),
        Tunable_B(false),
        Tunable_C(false),
        Tunable_D(false),
        TAG_A("0"),
        TAG_B("0"),
        TAG_C("0"),
        TAG_D("0")
  { reset(); }

  RadialEvaluator<T>* makeReplica() const override { return new RationalTwo2ndOrderFunctor(*this); }

  void reset() override
  {
  }

  void registerVariablesExclusive(TunableParamSet& active) override { active.mergeFrom(myParams); }

  inline component_type tally_walker_energies(component_type r) const override
  {
    component_type br(B * r);
    component_type dr(D * r);
    return (A * r + br * r) / (1.0 + C * C * r + dr * dr);
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override
  {
    component_type ar(A * r);
    component_type br(B * r);
    component_type cr(C * r);
    component_type dr(D * r);
    component_type invDenom(1.0 / (1.0 + C * cr + dr * dr));
    uFirstDeriv   = (A - A * dr * dr + br * (2.0 + C * cr)) * invDenom * invDenom;
    uSecondDeriv = -2.0 * (A * (C * C + 3.0 * dr * D - dr * dr * dr * D) + B * (-1.0 + dr * dr * (3.0 + C * cr))) * invDenom *
        invDenom * invDenom;
    return (A * r + br * r) * invDenom;
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    uThirdDeriv = 0;
    return tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
  }

  bool put(xmlNodePtr cur) override
  {
    component_type AParsed = A, BParsed = B, coef_buffer = C, DParsed = D;
    xmlNodePtr subtree_node = cur->xmlChildrenNode;
    bool updatedFlag    = false;
    while (subtree_node != NULL)
    {
      std::string cname((const char*)(subtree_node->name));
      if (cname == "run_option")
      {
        throw std::runtime_error(
            "Keyword 'run_option' has been replaced by 'var' in the 'jastrow_term' of pade2 Correlator!");
      }
      else if (cname == "var" || cname == "Var")
      {
        std::string param_id("0");
        std::string power_attr("B");
        std::string optimize_switch("yes");
        CoreAttributeSet param_option_set;
        param_option_set.add(param_id, "id");
        param_option_set.add(power_attr, "name");
        param_option_set.add(optimize_switch, "optimize");
        param_option_set.put(subtree_node);
        if (power_attr == "A")
        {
          TAG_A  = param_id;
          Tunable_A = (optimize_switch != "no");
          loadArrayContent(AParsed, subtree_node);
          updatedFlag = true;
        }
        else if (power_attr == "B")
        {
          TAG_B  = param_id;
          Tunable_B = (optimize_switch != "no");
          loadArrayContent(BParsed, subtree_node);
          updatedFlag = true;
        }
        else if (power_attr == "C")
        {
          TAG_C  = param_id;
          Tunable_C = (optimize_switch != "no");
          loadArrayContent(coef_buffer, subtree_node);
          updatedFlag = true;
        }
        else if (power_attr == "D")
        {
          TAG_D  = param_id;
          Tunable_D = (optimize_switch != "no");
          loadArrayContent(DParsed, subtree_node);
          updatedFlag = true;
        }
      }
      subtree_node = subtree_node->next;
    }
    if (updatedFlag)
    {
      A = AParsed;
      B = BParsed;
      C = coef_buffer;
      D = DParsed;
      reset();
      myParams.clear();
      if (Tunable_A)
        myParams.insert(TAG_A, B, true, optimize::FUNCTOR_P);
      if (Tunable_B)
        myParams.insert(TAG_B, B, true, optimize::FUNCTOR_P);
      if (Tunable_C)
        myParams.insert(TAG_C, C, true, optimize::GENERIC_P);
      if (Tunable_D)
        myParams.insert(TAG_D, D, true, optimize::GENERIC_P);
    }
    int report_indent_width = 5;
    run_log() << std::endl;
    myParams.print(run_log(), report_indent_width, true);

    return true;
  }

  inline component_type sumPairValues(const int iat,
                             const int rangeBegin,
                             const int rangeEnd,
                             const component_type* restrict _pairDistances,
                             component_type* restrict packedPairDistances) const override
  {
    component_type sum(0);
    for (int idx = rangeBegin; idx < rangeEnd; idx++)
      if (idx != iat)
        sum += tally_walker_energies(_pairDistances[idx]);
    return sum;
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
    for (int idx = rangeBegin; idx < rangeEnd; idx++)
    {
      valOut[idx] = tally_walker_energies(sepArray[idx], gradOut[idx], laplOut[idx]);
      gradOut[idx] /= sepArray[idx];
    }
    if (iat >= rangeBegin && iat < rangeEnd)
      valOut[iat] = gradOut[iat] = laplOut[iat] = component_type(0);
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<FixedVector<component_type, 3>>& param_derivs) override
  {
    component_type ar(A * r);
    component_type br(B * r);
    component_type cr(C * r);
    component_type dr(D * r);
    component_type r2(r * r);
    component_type dr2(D * r2);
    component_type drSq(dr * dr);
    component_type c2(C * C);
    component_type c2r(c2 * r);
    component_type invDenom(1.0 / (1.0 + c2r + drSq));
    component_type tp(A * r + br * r);
    component_type crSq(cr * cr);
    component_type drFourth(drSq * drSq);
    component_type invDenomSq(invDenom * invDenom);
    component_type invDenomCubed(invDenom * invDenomSq);
    component_type invDenomFourth(invDenomSq * invDenomSq);
    int i = 0;
    if (Tunable_A)
    {
      param_derivs[i][0] = r2 * invDenom;
      param_derivs[i][1] = r * (2.0 + c2r) * invDenomSq;
      param_derivs[i][2] = (2.0 - 2.0 * drSq * (3.0 + c2r)) * invDenomCubed;
      i++;
    }

    if (Tunable_B)
    {
      param_derivs[i][0] = -2.0 * cr * tp * invDenomSq;
      param_derivs[i][1] = -2 * cr * (A * (2.0 - 2.0 * drSq) + br * (3.0 + c2r - drSq)) * invDenomCubed;
      param_derivs[i][2] = 4.0 * C *
          (A * (-1.0 + 2.0 * c2r + 8.0 * drSq - 3.0 * drFourth) + br * (-3.0 - drFourth + 2.0 * drSq * (4.0 + c2r))) * invDenomFourth;
      i++;
    }

    if (Tunable_C)
    {
      param_derivs[i][0] = -2.0 * dr2 * tp * invDenomSq;
      param_derivs[i][1] = -2.0 * dr2 * (2.0 * br * (2.0 + c2r) + A * (3.0 + c2r - drSq)) * invDenomCubed;
      param_derivs[i][2] = -4.0 * dr *
          (br * (6.0 + 4.0 * c2r + c2 * crSq - 6.0 * drSq - 2.0 * c2r * drSq) +
           A * (3.0 + drFourth - 2.0 * drSq * (4.0 + c2r))) *
          invDenomFourth;
      i++;
    }
    return true;
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs)
  {
    component_type ar(A * r);
    component_type br(B * r);
    component_type cr(C * r);
    component_type dr(D * r);
    component_type r2(r * r);
    component_type dr2(D * r2);
    component_type drSq(dr * dr);
    component_type c2(C * C);
    component_type c2r(c2 * r);
    component_type invDenom(1.0 / (1.0 + c2r + drSq));
    component_type tp(A * r + br * r);
    component_type crSq(cr * cr);
    component_type drFourth(drSq * drSq);
    component_type invDenomSq(invDenom * invDenom);
    int i = 0;
    if (Tunable_A)
    {
      param_derivs[i] = r2 * invDenom;
      i++;
    }

    if (Tunable_B)
    {
      param_derivs[i] = -2.0 * cr * tp * invDenomSq;
      i++;
    }

    if (Tunable_C)
    {
      param_derivs[i] = -2.0 * dr2 * tp * invDenomSq;
      i++;
    }
    return true;
  }

  void syncVariableIndices(const TunableParamSet& active) override { myParams.resolveSlot(active); }

  void applyParamValuesExclusive(const TunableParamSet& active) override
  {
    if (myParams.size() == 0)
      return;

    int ia = myParams.mirror_sign(0);
    if (ia < 0)
      return;

    int i = 0;
    if (Tunable_A)
      A = std::real(myParams[i++] = active[ia++]);
    if (Tunable_B)
      B = std::real(myParams[i++] = active[ia++]);
    if (Tunable_C)
      C = std::real(myParams[i++] = active[ia++]);
    if (Tunable_D)
      D = std::real(myParams[i++] = active[ia++]);

    reset();
  }

  component_type f(component_type r) override { return tally_walker_energies(r); }

  component_type df(component_type r) override
  {
    component_type uFirstDeriv, uSecondDeriv;
    component_type res = tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
    return uFirstDeriv;
  }
};

template<class T>
struct ScaledRationalFunctor : public RadialEvaluator<T>
{
  using ParentTable      = RadialEvaluator<T>;
  using component_type = typename ParentTable::component_type;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;
  component_type A, B, C;
  component_type InvDecayLength, B2;

  explicit ScaledRationalFunctor(component_type a = 1.0, component_type b = 1.0, component_type c = 1.0) : A(a), B(b), C(c) { reset(); }

  RadialEvaluator<T>* makeReplica() const override { return new ScaledRationalFunctor(*this); }

  void reset() override
  {
    InvDecayLength = 1.0 / C;
    B2       = 2.0 * B;
  }

  void registerVariablesExclusive(TunableParamSet& active) override { active.mergeFrom(myParams); }

  inline component_type tally_walker_energies(component_type r) const override
  {
    component_type mappedR((1.0 - std::exp(-C * r)) * InvDecayLength);
    return A * mappedR / (1.0 + B * mappedR);
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override
  {
    component_type expDecay(std::exp(-C * r));
    component_type mappedR((1.0 - expDecay) * InvDecayLength);
    component_type u(1.0 / (1.0 + B * mappedR));
    component_type auu(A * u * u);
    uFirstDeriv = expDecay * auu;
    uSecondDeriv = -expDecay * auu * (C + B2 * expDecay * u);
    return A * u * mappedR;
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    component_type expDecay(std::exp(-C * r));
    component_type mappedR((1.0 - expDecay) * InvDecayLength);
    component_type u(1.0 / (1.0 + B * mappedR));
    component_type auu(A * u * u);
    uFirstDeriv = expDecay * auu;
    uSecondDeriv = -expDecay * auu * (C + B2 * expDecay * u);
    std::cerr << "Third derivative not imlemented for Pade functor.\n";
    return A * u * mappedR;
  }

  bool put(xmlNodePtr cur) override { return true; }

  void syncVariableIndices(const TunableParamSet& active) override { myParams.resolveSlot(active); }

  inline void applyParamValuesExclusive(const TunableParamSet& active) override
  {
    InvDecayLength = 1.0 / C;
    B2       = 2.0 * B;
  }

  component_type f(component_type r) override { return tally_walker_energies(r); }

  component_type df(component_type r) override
  {
    component_type uFirstDeriv, uSecondDeriv;
    component_type res = tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
    return uFirstDeriv;
  }
};
}
#endif
