
#ifndef SIMLIB_BACKEND_HANDLE_HEADER
#define SIMLIB_BACKEND_HANDLE_HEADER

#include "Collections/MinimalCollections/ParamTable.hpp"
#include "Threading/OmpSupport.h"

#include "MCDrivers/WaveFnTuning/GradientStepEngine.h"



namespace simlib
{
class BackendHandle
{
public:
  using WorkFloat          = MCTraits::WorkFloatType;
  using NumScalar         = MCTraits::ValueType;
  using HighPrecNumber  = MCTraits::FullReal;
  using PreciseValue = MCTraits::FullValue;

  virtual ~BackendHandle() = default;
  virtual void setUpSampling(int optimized_param_total, int planned_sample_total) = 0;
  virtual void addSample(const std::vector<HighPrecNumber>& sample_energies,
                          const ParamTable<NumScalar>& log_deriv_array,
                          const ParamTable<NumScalar>& ham_deriv_ratio_array,
                          int first_sample_index) = 0;
  virtual void endSampling() = 0;
};

class NullBackendHandle : public BackendHandle
{
public:
  void setUpSampling(int optimized_param_total, int planned_sample_total) override {}
  void addSample(const std::vector<HighPrecNumber>& sample_energies,
                  const ParamTable<NumScalar>& log_deriv_array,
                  const ParamTable<NumScalar>& ham_deriv_ratio_array,
                  int first_sample_index) override
  {}
  void endSampling() override {}
};

class DescentBackendHandle : public BackendHandle
{
private:
  GradientStepEngine& backend_;
  std::vector<PreciseValue> log_deriv_samples;
  std::vector<PreciseValue> energy_deriv_samples;

public:
  DescentBackendHandle(GradientStepEngine& random_generator) : backend_(random_generator) {}

  const std::vector<PreciseValue>& getRatioSamples() const { return log_deriv_samples; }

  void setUpSampling(int optimized_param_total, int planned_sample_total) override
  {
    backend_.allocateBuffers(omp_get_max_threads(), optimized_param_total);

    log_deriv_samples.resize(optimized_param_total + 1, 0.0);
    energy_deriv_samples.resize(optimized_param_total + 1, 0.0);
  }

  void addSample(const std::vector<HighPrecNumber>& sample_energies,
                  const ParamTable<NumScalar>& log_deriv_array,
                  const ParamTable<NumScalar>& ham_deriv_ratio_array,
                  int first_sample_index) override
  {
    const int current_batch_items = log_deriv_array.getNumRows();
    for (int batch_entry = 0; batch_entry < current_batch_items; batch_entry++)
    {
      log_deriv_samples[0] = 1.0;
      energy_deriv_samples[0]  = sample_energies[batch_entry];

      int optimized_param_total = log_deriv_samples.size() - 1;
      for (int j = 0; j < optimized_param_total; j++)
      {
        log_deriv_samples[j + 1] = static_cast<PreciseValue>(log_deriv_array[batch_entry][j]);
        energy_deriv_samples[j + 1]  = static_cast<PreciseValue>(ham_deriv_ratio_array[batch_entry][j]) +
            energy_deriv_samples[0] * static_cast<PreciseValue>(log_deriv_array[batch_entry][j]);
      }
      int ip = omp_get_thread_num();
      backend_.addSample(ip, log_deriv_samples, energy_deriv_samples, energy_deriv_samples, 1.0, 1.0);
    }
  }

  void endSampling() override { backend_.close_sampling(); }
};

}
#endif
