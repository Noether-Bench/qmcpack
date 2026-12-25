
#include "RadialEvaluator.h"
#include <iomanip>
#include <stdexcept>

namespace simlib
{
template<typename T>
void RadialEvaluator<T>::setSlopeAtOrigin(component_type cusp_value)
{}

template<typename T>
typename RadialEvaluator<T>::component_type RadialEvaluator<T>::tally_walker_energies(component_type r) const
{ throw std::runtime_error("RadialEvaluator::tally_walker_energies(r) not implemented"); }

template<typename T>
typename RadialEvaluator<T>::component_type RadialEvaluator<T>::tally_walker_energies(component_type r, component_type& uFirstDeriv, component_type& uSecondDeriv) const
{ throw std::runtime_error("RadialEvaluator::tally_walker_energies(r, uFirstDeriv, uSecondDeriv) not implemented"); }

template<typename T>
typename RadialEvaluator<T>::component_type RadialEvaluator<T>::tally_walker_energies(component_type r,
                                                                component_type& uFirstDeriv,
                                                                component_type& uSecondDeriv,
                                                                component_type& uThirdDeriv) const
{ throw std::runtime_error("RadialEvaluator::tally_walker_energies(r, uFirstDeriv, uSecondDeriv, uThirdDeriv) not implemented"); }

template<typename T>
typename RadialEvaluator<T>::component_type RadialEvaluator<T>::sumPairValues(const int iat,
                                                                 const int rangeBegin,
                                                                 const int rangeEnd,
                                                                 const component_type* restrict _pairDistances,
                                                                 component_type* restrict packedPairDistances) const
{ throw std::runtime_error("RadialEvaluator::sumPairValues not implemented"); }

template<typename T>
void RadialEvaluator<T>::evaluateVdl(const int iat,
                                   const int rangeBegin,
                                   const int rangeEnd,
                                   const component_type* _pairDistances,
                                   component_type* restrict _valuesOut,
                                   component_type* restrict _gradientsOut,
                                   component_type* restrict _laplaciansOut,
                                   component_type* restrict packedPairDistances,
                                   int* restrict pairIndices) const
{ throw std::runtime_error("RadialEvaluator::evaluateVdl not implemented"); }

template<typename T>
void RadialEvaluator<T>::batch_evaluateV(const int radial_group_total,
                                    const RadialEvaluator<T>* const radial_function_ptrs[],
                                    const int source_point_total,
                                    const int* source_species_ids,
                                    const int pair_total,
                                    const int* pair_anchor_index,
                                    const T* batch_separations,
                                    const int row_stride,
                                    T* batch_output_values,
                                    TransferBuffer& host_device_xfer) const
{ throw std::runtime_error("RadialEvaluator::batch_evaluateV not implemented"); }

template<typename T>
void RadialEvaluator<T>::batch_evaluateVDL(const int iat,
                                      const int radial_group_total,
                                      const RadialEvaluator<T>* const radial_function_ptrs[],
                                      const int source_point_total,
                                      const int* source_species_ids,
                                      const int nw,
                                      T* batch_vdl,
                                      const int padded_row_length,
                                      const T* batch_separations,
                                      T* batch_currentU,
                                      TransferBuffer& host_device_xfer) const
{ throw std::runtime_error("RadialEvaluator::batch_evaluateVDL not implemented"); }

template<typename T>
void RadialEvaluator<T>::batch_updateVDL(const int iat,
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
                                    TransferBuffer& host_device_xfer) const
{ throw std::runtime_error("RadialEvaluator::batch_updateVDL not implemented"); }

template<typename T>
void RadialEvaluator<T>::applyPeriodicBoundary(bool pbc_active)
{}

template<typename T>
bool RadialEvaluator<T>::collectOptimizerDerivs(component_type r, std::vector<simlib::FixedVector<component_type, 3>>& param_derivs)
{ return false; }

template<typename T>
bool RadialEvaluator<T>::collectOptimizerDerivs(component_type r, std::vector<component_type>& param_derivs)
{ return false; }

template<typename T>
void print(RadialEvaluator<T>& func, std::ostream& os, double extent)
{
  using component_type = typename RadialEvaluator<T>::component_type;
  int n           = 1000;
  component_type d     = extent == -1.0 ? func.cutoff_distance / n : extent / n;
  component_type r     = 0;
  component_type u, du;
  for (int i = 0; i < n; ++i)
  {
    u  = func.f(r);
    du = func.df(r);
    os << std::setw(22) << r << std::setw(22) << u << std::setw(22) << du << std::endl;
    r += d;
  }
}

template struct RadialEvaluator<float>;
template struct RadialEvaluator<double>;
template void print<float>(RadialEvaluator<float>& func, std::ostream& os, double extent);
template void print<double>(RadialEvaluator<double>& func, std::ostream& os, double extent);

}
