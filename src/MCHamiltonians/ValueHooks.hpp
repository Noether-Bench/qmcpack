
#ifndef SIMLIB_VALUE_HOOKS_HPP
#define SIMLIB_VALUE_HOOKS_HPP

#include <complex>
#include <functional>
#include <string>
#include <unordered_map>
#include "type_traits/template_kinds.hpp"
#include "CoreContainers/CoreVector.h"

namespace simlib
{

template<typename T>
class ValueHookVector
{
public:
  using ReportCallback =
      std::function<void(const int walker_slot, const std::string& name, const Vector<T>& values)>;
  ValueHookVector(const std::string& name, ReportCallback report_callback) : print_report(report_callback), tally_label_(name) {}
  ReportCallback print_report;
  const std::string& get_name() const { return tally_label_; }

private:
  const std::string tally_label_;
};

template<typename T>
struct ValueHookOption
{
  ValueHookOption(const std::vector<ValueHookVector<T>>& le, const std::vector<ValueHookVector<T>>& li)
      : electron_hooks(le), ion_hooks(li)
  {}
  const std::vector<ValueHookVector<T>>& electron_hooks;
  const std::vector<ValueHookVector<T>>& ion_hooks;
};

template<typename T>
using CohortEnergyValues = std::unordered_map<std::string, std::vector<Vector<T>>>;

template<typename T>
void reducePerParticleValues(const CohortEnergyValues<T>& cohort_values_in, std::vector<Vector<T>>& per_walker_values);

extern template void reducePerParticleValues<double>(const CohortEnergyValues<double>& cohort_values_in,
                                                        std::vector<Vector<double>>& per_walker_values);

extern template void reducePerParticleValues<float>(const CohortEnergyValues<float>& cohort_values_in,
                                                       std::vector<Vector<float>>& per_walker_values);

extern template void reducePerParticleValues<std::complex<double>>(
    const CohortEnergyValues<std::complex<double>>& cohort_values_in,
    std::vector<Vector<std::complex<double>>>& per_walker_values);

extern template void reducePerParticleValues<std::complex<float>>(
    const CohortEnergyValues<std::complex<float>>& cohort_values_in,
    std::vector<Vector<std::complex<float>>>& per_walker_values);
}


#endif
