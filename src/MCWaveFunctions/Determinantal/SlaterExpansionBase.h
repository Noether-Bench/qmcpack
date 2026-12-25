
#ifndef SIMLIB_SLATEREXPANSION_BASE_H
#define SIMLIB_SLATEREXPANSION_BASE_H

#include <memory>
#include <string>
#include <vector>

#include "MCWaveFunctions/PsiPart.h"
#include "MCWaveFunctions/TunableObject.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"

namespace simlib
{
struct ConfigData
{
  using WorkFloatType  = PsiPart::WorkFloatType;
  using ValueType = PsiPart::ValueType;

  std::vector<ValueType> config_coeffs;
  std::vector<size_t> terms_per_config;
  std::vector<WorkFloatType> term_weights;
};

class SlaterExpansionBase : public PsiPart, public TunableObject
{
public:
  explicit SlaterExpansionBase(const std::string& obj_name) : TunableObject(obj_name) {}
  ~SlaterExpansionBase() override = default;

  bool isAntisymmetric() const final { return true; }
  bool hasMultipleDeterminants() const final { return true; }
  bool hasOptimizableOrbitals() const override { return true; }

  int countSlaterDets() const { return static_cast<int>(C->size()); }
  const std::vector<ValueType>& get_expansion_coefs() const { return *C; }
  const std::vector<std::vector<size_t>>& get_coef_to_node() const { return *coef_to_node; }
  const std::vector<ValueType>& getCoeffVector() const;

  void registerVariablesExclusive(TunableParamSet& active) override;
  void applyParamValuesExclusive(const TunableParamSet& active) override;

  virtual void calcIndividualBlockRatios(Vector<ValueType>& ratio_values)                           = 0;
  virtual std::vector<TrialWFDerivEvaluator::DetExcitationView> getSpinBlockViews() const = 0;

protected:
  void initializeCoeffs(std::shared_ptr<const std::vector<std::vector<size_t>>> Coeff_config_map_in,
                    std::shared_ptr<std::vector<ValueType>> Coeff_in,
                    std::shared_ptr<TunableParamSet> coeff_vars_in,
                    std::shared_ptr<ConfigData> config_data_in,
                    bool coeff_optimizable);
  void duplicateCoeffStateFrom(const SlaterExpansionBase& other);
  void syncCoeffIndices(const TunableParamSet& active);
  bool hasActiveCoeffVars() const;

  std::shared_ptr<const std::vector<std::vector<size_t>>> coef_to_node;
  std::shared_ptr<std::vector<ValueType>> C;
  std::shared_ptr<TunableParamSet> myParams;
  std::shared_ptr<ConfigData> config_data_;
  bool Coeff_Optimizable = false;
};
}
#endif
