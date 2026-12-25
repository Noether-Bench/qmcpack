

#ifndef SIMLIB_TUNABLEOBJECT_H
#define SIMLIB_TUNABLEOBJECT_H

#include "OptimizableParams.h"
#include "type_traits/template_kinds.hpp"

namespace simlib
{
using TunableParamSet = optimize::OptimizableParams;

class TunableObject
{
private:
  const std::string tally_label_;
  bool is_tuned_ = false;

protected:
  TunableParamSet myParams;

public:
  TunableObject(const std::string& name) : tally_label_(name) {}
  virtual ~TunableObject() = default;

  bool isIncludedInOptimization() const { return is_tuned_; }
  const std::string& displayName() const { return tally_label_; }

  virtual void registerVariablesExclusive(TunableParamSet& active) = 0;

  virtual void applyParamValuesExclusive(const TunableParamSet& active) = 0;

  void setIncludedInOptimization(bool state) { is_tuned_ = state; }

  virtual void logOptimizerStatus(std::ostream& os) {}

  virtual void saveOptParams(h5io_store& output_archive) {};

  virtual void restoreOptParams(h5io_store& hin) {};
};

class UniqueTunableRefs : public RefList<TunableObject>
{
public:
  TunableObject& operator[](size_t i) const { return RefList<TunableObject>::operator[](i); }

  void push_back(TunableObject& obj)
  {
    if (obj.displayName().empty())
      throw std::logic_error("BUG!! Only named TunableObject object can be added to UniqueTunableRefs!");
    auto result =
        std::find_if(begin(), end(), [&](TunableObject& xml_element_node) { return xml_element_node.displayName() == obj.displayName(); });
    if (result == end())
      RefList<TunableObject>::push_back(obj);
  }
};

}
#endif
