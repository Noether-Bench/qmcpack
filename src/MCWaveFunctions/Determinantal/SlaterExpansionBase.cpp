
#include "MCWaveFunctions/Determinantal/SlaterExpansionBase.h"

#include <cassert>

namespace simlib
{
void SlaterExpansionBase::applyParamValuesExclusive(const TunableParamSet& active)
{
  if (!Coeff_Optimizable || !myParams)
    return;

  if (config_data_)
  {
    ValueType* restrict CSFcoeff_p = config_data_->config_coeffs.data();
    for (size_t i = 0; i < config_data_->config_coeffs.size() - 1; ++i)
    {
      const int loc = myParams->mirror_sign(i);
      if (loc >= 0)
        CSFcoeff_p[i + 1] = (*myParams)[i] = active[loc];
    }
    size_t cnt                              = 0;
    ValueType* restrict C_p                 = C->data();
    const WorkFloatType* restrict Config_weight_p = config_data_->term_weights.data();
    for (size_t i = 0; i < config_data_->terms_per_config.size(); ++i)
      for (size_t k = 0; k < config_data_->terms_per_config[i]; ++k)
      {
        C_p[cnt] = CSFcoeff_p[i] * Config_weight_p[cnt];
        ++cnt;
      }
  }
  else
  {
    ValueType* restrict C_p = C->data();
    for (size_t i = 0; i < C->size() - 1; ++i)
    {
      const int loc = myParams->mirror_sign(i);
      if (loc >= 0)
        C_p[i + 1] = (*myParams)[i] = active[loc];
    }
  }
}

void SlaterExpansionBase::registerVariablesExclusive(TunableParamSet& active)
{
  if (Coeff_Optimizable && myParams && myParams->size())
  {
    myParams->setSlotsIdentity();
    active.mergeFrom(*myParams);
  }
}

void SlaterExpansionBase::initializeCoeffs(std::shared_ptr<const std::vector<std::vector<size_t>>> Coeff_config_map_in,
                                      std::shared_ptr<std::vector<ValueType>> Coeff_in,
                                      std::shared_ptr<TunableParamSet> coeff_vars_in,
                                      std::shared_ptr<ConfigData> config_data_in,
                                      bool coeff_optimizable)
{
  coef_to_node         = std::move(Coeff_config_map_in);
  C              = std::move(Coeff_in);
  myParams         = std::move(coeff_vars_in);
  config_data_      = std::move(config_data_in);
  Coeff_Optimizable = coeff_optimizable;
}

const std::vector<PsiPart::ValueType>& SlaterExpansionBase::getCoeffVector() const
{
  assert(!config_data_);
  return *C;
}

bool SlaterExpansionBase::hasActiveCoeffVars() const
{
  if (!Coeff_Optimizable || !myParams)
    return false;
  for (int k = 0; k < myParams->size(); ++k)
    if (myParams->mirror_sign(k) >= 0)
      return true;
  return false;
}

void SlaterExpansionBase::duplicateCoeffStateFrom(const SlaterExpansionBase& other)
{
  coef_to_node         = other.coef_to_node;
  C              = other.C;
  myParams         = other.myParams;
  config_data_      = other.config_data_;
  Coeff_Optimizable = other.Coeff_Optimizable;
}

void SlaterExpansionBase::syncCoeffIndices(const TunableParamSet& active)
{
  if (Coeff_Optimizable && myParams)
    myParams->resolveSlot(active);
}
}
