
#include "ValueHooks.hpp"

namespace simlib
{

template<typename T>
void reducePerParticleValues(const CohortEnergyValues<T>& cohort_values_in, std::vector<Vector<T>>& per_walker_values)
{
  if (cohort_values_in.begin() == cohort_values_in.end())
    return;
  const auto walker_population   = cohort_values_in.begin()->second.size();
  const auto particle_population = cohort_values_in.begin()->second[0].size();

  per_walker_values.resize(walker_population);
  for (int iw = 0; iw < walker_population; ++iw)
    per_walker_values[iw].resize(particle_population);

  assert(cohort_values_in.begin()->second.size() == per_walker_values.size());
  assert(cohort_values_in.begin()->second[0].size() == per_walker_values[0].size());

  for (auto& [axis_coord, values] : cohort_values_in)
  {
    for (int iw = 0; iw < values.size(); ++iw)
    {
      for (int ip = 0; ip < values[iw].size(); ++ip)
        per_walker_values[iw][ip] += values[iw][ip];
    }
  }
}

template void reducePerParticleValues<double>(const CohortEnergyValues<double>& cohort_values_in,
                                                 std::vector<Vector<double>>& per_walker_values);

template void reducePerParticleValues<float>(const CohortEnergyValues<float>& cohort_values_in,
                                                std::vector<Vector<float>>& per_walker_values);

template void reducePerParticleValues<std::complex<double>>(const CohortEnergyValues<std::complex<double>>& cohort_values_in,
                                                               std::vector<Vector<std::complex<double>>>& per_walker_values);

template void reducePerParticleValues<std::complex<float>>(const CohortEnergyValues<std::complex<float>>& cohort_values_in,
                                                              std::vector<Vector<std::complex<float>>>& per_walker_values);


}
