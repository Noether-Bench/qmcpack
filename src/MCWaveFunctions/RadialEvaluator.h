

#ifndef SIMLIB_RADIALEVALUATOR_H
#define SIMLIB_RADIALEVALUATOR_H

#include "TunableObject.h"
#include "CoreData/CoreElementBase.h"
#include "CoreContainers/FixedVector.h"
#include "OmpDevice/MappedAlignedAllocators.hpp"
#include <iostream>
#include <vector>

namespace simlib
{
template<typename T>
struct RadialEvaluator : public TunableObject
{
  using component_type = T;
  using TransferBuffer = Vector<char, PageLockedMappedAllocator<char>>;
  using TunableObject::myParams;
  component_type cutoff_distance = 0.0;
  inline RadialEvaluator(const std::string& name = "") : TunableObject(name) {}

  using TunableObject::registerVariablesExclusive;

  virtual void syncVariableIndices(const TunableParamSet& active) = 0;

  using TunableObject::applyParamValuesExclusive;

  virtual RadialEvaluator* makeReplica() const = 0;

  virtual void reset() = 0;

  virtual component_type f(component_type r) = 0;

  virtual component_type df(component_type r) = 0;

  virtual component_type tally_walker_energies(component_type r) const;

  virtual component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const;

  virtual component_type tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv, component_type& uThirdDeriv) const;

  virtual component_type sumPairValues(const int iat,
                              const int rangeBegin,
                              const int rangeEnd,
                              const component_type* restrict _pairDistances,
                              component_type* restrict packedPairDistances) const;

  virtual void evaluateVdl(const int iat,
                           const int rangeBegin,
                           const int rangeEnd,
                           const component_type* _pairDistances,
                           component_type* restrict _valuesOut,
                           component_type* restrict _gradientsOut,
                           component_type* restrict _laplaciansOut,
                           component_type* restrict packedPairDistances,
                           int* restrict pairIndices) const;

  virtual void batch_evaluateV(const int radial_group_total,
                            const RadialEvaluator<T>* const radial_function_ptrs[],
                            const int source_point_total,
                            const int* source_species_ids,
                            const int pair_total,
                            const int* pair_anchor_index,
                            const T* batch_separations,
                            const int row_stride,
                            T* batch_output_values,
                            TransferBuffer& host_device_xfer) const;

  virtual void batch_evaluateVDL(const int iat,
                              const int radial_group_total,
                              const RadialEvaluator<T>* const radial_function_ptrs[],
                              const int source_point_total,
                              const int* source_species_ids,
                              const int nw,
                              T* batch_vdl,
                              const int padded_row_length,
                              const T* batch_separations,
                              T* batch_currentU,
                              TransferBuffer& host_device_xfer) const;

  virtual void batch_updateVDL(const int iat,
                            const int radial_group_total,
                            const RadialEvaluator<T>* const radial_function_ptrs[],
                            const int source_point_total,
                            const int* source_species_ids,
                            const int nw,
                            T* batch_vdl,
                            const int padded_row_length,
                            const T* batch_separations,
                            const std::vector<bool>& accepted_flags,
                            T* batch_proposedU,
                            T* batch_currentU,
                            TransferBuffer& host_device_xfer) const;

  virtual bool put(xmlNodePtr cur) = 0;

  virtual void setSlopeAtOrigin(component_type cusp_value);

  virtual void applyPeriodicBoundary(bool pbc_active);

  virtual bool collectOptimizerDerivs(component_type r, std::vector<simlib::FixedVector<component_type, 3>>& param_derivs);

  virtual bool collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs);
};

template<typename T>
void print(RadialEvaluator<T>& func, std::ostream& os, double extent = -1.0);

extern template struct RadialEvaluator<float>;
extern template struct RadialEvaluator<double>;
extern template void print<float>(RadialEvaluator<float>& func, std::ostream& os, double extent);
extern template void print<double>(RadialEvaluator<double>& func, std::ostream& os, double extent);

}

#endif
