

#ifndef SIMLIB_CUSPCORRECTIONFUNCTOR_H
#define SIMLIB_CUSPCORRECTIONFUNCTOR_H
#include "RadialEvaluator.h"
#include "CoreData/AttributeCollection.h"
#include <cmath>
#include <stdexcept>
#include "CoreContainers/FixedVector.h"
#include "MiscTools/TraceScopeLog.h"
#include "StringHelpers.hpp"
#include "OmpDevice/MappedAlignedAllocators.hpp"

namespace simlib
{

template<class T>
struct CuspCorrectionFunctor : public RadialEvaluator<T>
{
  using ParentTable      = RadialEvaluator<T>;
  using component_type = typename ParentTable::component_type;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;

  bool Tunable_A;
  bool Vary_R0;
  bool Tunable_B;
  component_type A;
  component_type R0;
  std::vector<component_type> B;
  std::string TAG_A;
  std::string TAG_R0;
  std::string TAG_B;


  CuspCorrectionFunctor(const std::string& buffer_label)
      : RadialEvaluator<T>(buffer_label),
        Tunable_A(false),
        Vary_R0(true),
        Tunable_B(true),
        A(1.0),
        R0(0.06),
        TAG_A("string_not_set"),
        TAG_R0("string_not_set"),
        TAG_B("string_not_set")
  {
    cutoff_distance = 1.0e4;
    reset();
  }

  void setSlopeAtOrigin(component_type cusp_value) override
  {
    A     = cusp_value;
    Tunable_A = false;
    reset();
  }

  RadialEvaluator<T>* makeReplica() const override { return new CuspCorrectionFunctor(*this); }

  void reset() override
  {
  }

  inline component_type tally_walker_energies(component_type r) const override
  {
    if (r >= cutoff_distance)
      return 0.0;

    const component_type s = r / R0;

    component_type sigma_total = 0.0;
    component_type sn      = s * s;
    for (int i = 0; i < B.size(); i++)
    {
      sigma_total += B[i] * sn / (1.0 + sn);
      sn *= s;
    }

    return -1.0 * std::exp(-s) * (A * R0 + sigma_total);
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override
  {
    if (r >= cutoff_distance)
    {
      uFirstDeriv   = 0.0;
      uSecondDeriv = 0.0;
      return 0.0;
    }

    const component_type s = r / R0;

    const component_type ex = std::exp(-s);

    component_type sigma_total_0 = 0.0;
    component_type sigma_total_1 = 0.0;
    component_type sigma_total_2 = 0.0;
    component_type n         = 2.0;
    component_type sn        = s * s;
    component_type sPowM1      = s;
    component_type sPowM2      = 1.0;
    for (int i = 0; i < B.size(); i++)
    {
      const component_type d       = 1.0 + sn;
      const component_type d2      = d * d;
      const component_type sOverD  = s / d;
      const component_type countOverD2 = n / d2;
      sigma_total_0 += B[i] * sn / d;
      sigma_total_1 += B[i] * (sn * sn + sn - n * sPowM1) / d2;
      sigma_total_2 += B[i] * sPowM2 * (d * countOverD2 * countOverD2 * (sn - 1.0) + countOverD2 * (1.0 + 2.0 * s) - sOverD * s);
      sPowM2 = sPowM1;
      sPowM1 = sn;
      sn *= s;
      n += 1.0;
    }

    const component_type decayOverR0  = ex / R0;
    const component_type decayOverR02 = decayOverR0 / R0;

    uFirstDeriv = A * ex + decayOverR0 * sigma_total_1;

    uSecondDeriv = -A * decayOverR0 + decayOverR02 * sigma_total_2;

    return -1.0 * ex * (A * R0 + sigma_total_0);
  }

  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    ScopeTracer PRE("CuspCorrectionFunctor", "tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv)");
    PRE.error("tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv) not implemented for CuspCorrectionFunctor", true);
    return 0.0;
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
          batch_output_values[ip] += radial_fn.tally_walker_energies(batch_separations[ip * row_stride + j]);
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

  inline component_type f(component_type r) override
  {
    if (r >= cutoff_distance)
      return 0.0;
    return tally_walker_energies(r);
  }

  inline component_type df(component_type r) override
  {
    if (r >= cutoff_distance)
      return 0.0;
    component_type du, d2u;
    tally_walker_energies(r, du, d2u);
    return du;
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<FixedVector<component_type, 3>>& param_derivs) override
  {
    const component_type s = r / R0;

    const component_type ex = std::exp(-s);

    const component_type decayOverR0  = ex / R0;
    const component_type decayOverR02 = decayOverR0 / R0;
    const component_type decayOverR03 = decayOverR02 / R0;

    int i = 0;

    if (Tunable_A)
    {
      param_derivs[i][0] = -ex * R0;
      param_derivs[i][1] = ex;
      param_derivs[i][2] = -decayOverR0;
      ++i;
    }

    if (Vary_R0)
    {
      component_type n         = 2.0;
      component_type sn        = s * s;
      component_type sPowM1      = s;
      component_type sPowM2      = 1.0;
      component_type sigma_total_0 = 0.0;
      component_type sigma_total_1 = 0.0;
      component_type sigma_total_2 = 0.0;
      for (int j = 0; j < B.size(); j++)
      {
        const component_type d       = 1.0 + sn;
        const component_type d2      = d * d;
        const component_type sOverD  = s / d;
        const component_type countOverD2 = n / d2;
        sigma_total_0 += B[j] * sn * (countOverD2 - sOverD);
        sigma_total_1 += B[j] * sPowM1 * (d * countOverD2 * countOverD2 * (1.0 - sn) - 2.0 * countOverD2 * s + sOverD * (s - 1.0));
        sigma_total_2 += B[j] * sPowM2 *
            (s * (3.0 * s - 1.0) * countOverD2 - s * (s - 2.0) * sOverD +
             (n + n * sn * (sn - 4.0) + (3.0 * s + 1.0) * (sn * sn - 1.0)) * countOverD2 * countOverD2);
        sPowM2 = sPowM1;
        sPowM1 = sn;
        sn *= s;
        n += 1.0;
      }

      const component_type cusp_term_0 = -A * ex * (s + 1.0);
      const component_type cusp_term_1 = A * decayOverR0 * s;
      const component_type cusp_term_2 = -A * decayOverR02 * (s - 1.0);

      param_derivs[i][0] = cusp_term_0 + decayOverR0 * sigma_total_0;
      param_derivs[i][1] = cusp_term_1 + decayOverR02 * sigma_total_1;
      param_derivs[i][2] = cusp_term_2 + decayOverR03 * sigma_total_2;

      ++i;
    }

    if (Tunable_B)
    {
      component_type n    = 2.0;
      component_type sn   = s * s;
      component_type sPowM1 = s;
      component_type sPowM2 = 1.0;
      for (int j = 0; j < B.size(); j++)
      {
        const component_type d       = 1.0 + sn;
        const component_type d2      = d * d;
        const component_type sOverD  = s / d;
        const component_type countOverD2 = n / d2;

        param_derivs[i][0] = -ex * sn / d;

        param_derivs[i][1] = decayOverR0 * (sn * sn + sn - n * sPowM1) / d2;

        param_derivs[i][2] = decayOverR02 * sPowM2 * (d * countOverD2 * countOverD2 * (sn - 1.0) + countOverD2 * (1.0 + 2.0 * s) - sOverD * s);

        sPowM2 = sPowM1;
        sPowM1 = sn;
        sn *= s;
        n += 1.0;

        ++i;
      }
    }

    return true;
  }

  inline bool collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs) override
  {
    const component_type s = r / R0;

    const component_type ex = std::exp(-s);

    const component_type decayOverR0 = ex / R0;

    int i = 0;

    if (Tunable_A)
    {
      param_derivs[i] = -ex * R0;
      ++i;
    }

    if (Vary_R0)
    {
      component_type n       = 2.0;
      component_type sn      = s * s;
      component_type sigma_total = 0.0;
      for (int j = 0; j < B.size(); j++)
      {
        const component_type d       = 1.0 + sn;
        const component_type d2      = d * d;
        const component_type sOverD  = s / d;
        const component_type countOverD2 = n / d2;
        sigma_total += B[j] * sn * (countOverD2 - sOverD);
        sn *= s;
        n += 1.0;
      }

      const component_type cusp_term = -A * ex * (s + 1.0);

      param_derivs[i] = cusp_term + decayOverR0 * sigma_total;

      ++i;
    }

    if (Tunable_B)
    {
      component_type sn = s * s;
      for (int j = 0; j < B.size(); j++)
      {
        param_derivs[i] = -ex * sn / (1.0 + sn);
        sn *= s;
        ++i;
      }
    }

    return true;
  }

  template<class U>
  void load_param_from_node(ScopeTracer& PRE,
                             xmlNodePtr cur,
                             U& target_var,
                             std::string& id_out,
                             bool& vary_out)
  {
    std::string id("string_not_set");
    std::string name("string_not_set");
    std::string optimize("string_not_set");
    CoreAttributeSet param_option_set;
    param_option_set.add(id, "id");
    param_option_set.add(name, "name");
    param_option_set.add(optimize, "optimize");
    param_option_set.put(cur);

    loadArrayContent(target_var, cur);

    if (id != "string_not_set")
      id_out = id;

    optimize = lowercaseCopy(optimize);
    if (optimize == "yes")
    {
      if (id == "string_not_set")
        PRE.error("\"id\" must be set if we are going to optimize variable " + name, true);
      vary_out = true;
      myParams.insert(id, target_var, vary_out, optimize::GENERIC_P);
    }
    else if (optimize == "no")
    {
      vary_out = false;
    }
    else if (optimize != "string_not_set")
    {
      PRE.error("Unrecognized value for \"optimize\". Should be either yes or no", true);
    }
  }

  bool put(xmlNodePtr cur) override
  {
    ScopeTracer PRE("CuspCorrectionFunctor", "put(xmlNodePtr)");

    component_type reach_dist  = -1.0;
    component_type user_cusp = -1.0;

    CoreAttributeSet param_option_set;
    param_option_set.add(reach_dist, "cut_radius");
    param_option_set.add(reach_dist, "min_spacing");
    param_option_set.add(user_cusp, "cusp_value");
    param_option_set.put(cur);

    if (reach_dist > 0.0)
      cutoff_distance = reach_dist;

    if (user_cusp > 0.0)
      setSlopeAtOrigin(user_cusp);

    xmlNodePtr childCursor = cur->xmlChildrenNode;
    while (childCursor != NULL)
    {
      if (xmlIsBlankNode(childCursor))
      {
        childCursor = childCursor->next;
        continue;
      }

      std::string cname(lowercaseCopy(xmlStrToChars(childCursor->name)));
      if (cname == "var")
      {
        std::string var_name("string_not_set");
        CoreAttributeSet att;
        att.add(var_name, "name");
        att.put(childCursor);

        if (var_name == "A")
          load_param_from_node(PRE, childCursor, A, TAG_A, Tunable_A);
        else if (var_name == "R0")
          load_param_from_node(PRE, childCursor, R0, TAG_R0, Vary_R0);
        else if (var_name == "string_not_set")
          PRE.error("variable name not set", true);
        else
          PRE.error("unrecognized variable name: " + var_name, true);
      }

      else if (cname == "expansion_weights_tag")
      {
        std::string id("string_not_set");
        std::string type("string_not_set");
        std::string optimize("string_not_set");
        CoreAttributeSet att;
        att.add(id, "id");
        att.add(type, "type");
        att.add(optimize, "optimize");
        att.put(childCursor);

        if (type != "NdArray")
          PRE.error("CuspCorrectionFunctor expected amplitude parameter array type to be \"NdArray\"", true);

        loadArrayContent(B, childCursor);

        if (id != "string_not_set")
          TAG_B = id;

        optimize = lowercaseCopy(optimize);
        if (optimize == "yes")
        {
          if (id == "string_not_set")
            PRE.error("\"id\" must be set if we are going to optimize B amplitudes", true);
          Tunable_B = true;
          for (int i = 0; i < B.size(); i++)
          {
            std::stringstream labelBuf;
            labelBuf << TAG_B << "_" << i;
            myParams.insert(labelBuf.str(), B.at(i), Tunable_B, optimize::GENERIC_P);
          }
        }
        else if (optimize == "no")
        {
          Tunable_B = false;
        }
        else if (optimize != "string_not_set")
        {
          PRE.error("Unrecognized value for \"optimize\". Should be either yes or no", true);
        }
      }

      else
      {
        PRE.error("\"" + cname +
                      "\" is not a recognized value for \"cname\". Allowed values are \"var\" and \"expansion_weights_tag\"",
                  true);
      }

      childCursor = childCursor->next;
    }

    run_summary() << "    ---------------------------------------------------------" << std::endl;
    run_summary() << "                       cusp variable A: " << A << std::endl;
    run_summary() << "                        soft cutoff R0: " << R0 << std::endl;
    run_summary() << "    sigmoidal expansion amplitudes B:";
    for (int i = 0; i < B.size(); i++)
      run_summary() << " " << B.at(i);
    run_summary() << std::endl;
    run_summary() << "                    hard cutoff radius: " << cutoff_distance << std::endl;
    run_summary() << "                                 Tunable_A: " << (Tunable_A ? "yes" : "no") << std::endl;
    run_summary() << "                                Vary_R0: " << (Vary_R0 ? "yes" : "no") << std::endl;
    run_summary() << "                                 Tunable_B: " << (Tunable_B ? "yes" : "no") << std::endl;

    reset();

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
        if (Vary_R0)
          R0 = std::real(myParams[i++] = active[ia++]);
        for (int j = 0; Tunable_B && j < B.size(); j++)
          B.at(j) = std::real(myParams[i++] = active[ia++]);
      }
      reset();
    }
  }
};

}
#endif
