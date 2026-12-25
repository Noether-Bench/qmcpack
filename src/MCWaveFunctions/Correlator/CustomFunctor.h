



#ifndef SIMLIB_CUSTOMFUNCTOR_H
#define SIMLIB_CUSTOMFUNCTOR_H
#include "RadialEvaluator.h"
#include "CoreData/AttributeCollection.h"
#include <cmath>
#include "CoreContainers/FixedVector.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"


namespace simlib
{
template<class T>
struct CustomFunctor : public RadialEvaluator<T>
{
  using ParentTable      = RadialEvaluator<T>;
  using component_type = typename ParentTable::component_type;
  using ParentTable::cutoff_distance;
  using ParentTable::myParams;
  bool Tunable_A;
  component_type A;
  std::string TAG_A;


  bool Tunable_B;
  component_type B;
  std::string TAG_B;


  CustomFunctor(const std::string& buffer_label) : RadialEvaluator<T>(buffer_label) { reset(); }

  void setSlopeAtOrigin(component_type cusp_value) override
  {
    A     = cusp_value;
    Tunable_A = false;
    reset();
  }


  RadialEvaluator<T>* makeReplica() const override { return new CustomFunctor(*this); }

  void reset() override {}



  inline component_type tally_walker_energies(component_type r) const override { return A * r / (B * r + 1) - A / B; }



  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const override
  {
    uFirstDeriv   = -A * B * r / ((B * r + 1) * (B * r + 1)) + A / (B * r + 1);
    uSecondDeriv = 2 * A * B * (B * r / (B * r + 1) - 1) / ((B * r + 1) * (B * r + 1));
    return A * r / (B * r + 1) - A / B;
  }



  inline component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const override
  {
    uFirstDeriv   = -A * B * r / ((B * r + 1) * (B * r + 1)) + A / (B * r + 1);
    uSecondDeriv = 2 * A * B * (B * r / (B * r + 1) - 1) / ((B * r + 1) * (B * r + 1));
    uThirdDeriv = 6 * A * ((B) * (B)) * (-B * r / (B * r + 1) + 1) / std::pow(B * r + 1, 3);
    return A * r / (B * r + 1) - A / B;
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

  inline component_type f(component_type r) override { return tally_walker_energies(r); }

  inline component_type df(component_type r) override
  {
    component_type uFirstDeriv, uSecondDeriv;
    component_type res = tally_walker_energies(r, uFirstDeriv, uSecondDeriv);
    return uFirstDeriv;
  }


  inline bool collectOptimizerDerivs(component_type r, std::vector<FixedVector<component_type, 3>>& param_derivs) override
  {
    int i = 0;

    if (Tunable_A)
    {
      param_derivs[i][0] = r / (B * r + 1) - 1 / B;
      param_derivs[i][1] = -B * r / ((B * r + 1) * (B * r + 1)) + 1.0 / (B * r + 1);
      param_derivs[i][2] = 2 * B * (B * r / (B * r + 1) - 1) / ((B * r + 1) * (B * r + 1));
      ++i;
    }

    if (Tunable_B)
    {
      param_derivs[i][0] = -A * ((r) * (r)) / ((B * r + 1) * (B * r + 1)) + A / ((B) * (B));
      param_derivs[i][1] = 2 * A * B * ((r) * (r)) / std::pow(B * r + 1, 3) - 2 * A * r / ((B * r + 1) * (B * r + 1));
      param_derivs[i][2] = -4 * A * B * r * (B * r / (B * r + 1) - 1) / std::pow(B * r + 1, 3) +
          2 * A * B * (-B * ((r) * (r)) / ((B * r + 1) * (B * r + 1)) + r / (B * r + 1)) / ((B * r + 1) * (B * r + 1)) +
          2 * A * (B * r / (B * r + 1) - 1) / ((B * r + 1) * (B * r + 1));
      ++i;
    }

    return true;
  }


  inline bool collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs) override
  {
    int i = 0;

    if (Tunable_A)
    {
      param_derivs[i] = r / (B * r + 1) - 1 / B;
      ++i;
    }

    if (Tunable_B)
    {
      param_derivs[i] = -A * ((r) * (r)) / ((B * r + 1) * (B * r + 1)) + A / ((B) * (B));
      ++i;
    }


    return true;
  }



  bool put(xmlNodePtr cur) override
  {
    cur = cur->xmlChildrenNode;
    while (cur != NULL)
    {
      std::string cname((const char*)(cur->name));
      if (cname == "var")
      {
        std::string param_id;
        std::string power_attr;
        CoreAttributeSet param_option_set;
        param_option_set.add(param_id, "id");
        param_option_set.add(power_attr, "name");
        param_option_set.put(cur);

        if (power_attr == "A")
        {
          TAG_A = param_id;
          loadArrayContent(A, cur);
          Tunable_A = true;
        }

        if (power_attr == "B")
        {
          TAG_B = param_id;
          loadArrayContent(B, cur);
          Tunable_B = true;
        }
      }
      cur = cur->next;
    }
    reset();
    myParams.clear();

    if (Tunable_A)
      myParams.insert(TAG_A, A, Tunable_A, optimize::GENERIC_P);

    if (Tunable_B)
      myParams.insert(TAG_B, B, Tunable_B, optimize::GENERIC_P);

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
          B = std::real(myParams[i++] = active[ia++]);
      }
      reset();
    }
  }
};


}
#endif
