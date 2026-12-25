

#ifndef SIMLIB_OPTIMIZE_PARAMREGISTRY_H
#define SIMLIB_OPTIMIZE_PARAMREGISTRY_H
#include "config.h"
#include <map>
#include <vector>
#include <iostream>
#include <complex>
#include "ConfigDefs.h"

namespace simlib
{
class h5io_store;
}

namespace optimize
{
enum
{
  GENERIC_P = 0,
  FUNCTOR_P,
  FUNCTOR_K,
  LINEAR_COEFF,
  ORBITAL_P,
  COORD_XFORM_P
};

struct OptimizableParams
{
  using component_type       = simlib::MCTraits::WorkFloatType;
  using pair_type       = std::pair<std::string, component_type>;
  using name_kind_type = std::pair<std::string, int>;
  using iterator        = std::vector<pair_type>::iterator;
  using const_iterator  = std::vector<pair_type>::const_iterator;
  using size_type       = std::vector<pair_type>::size_type;

private:
  int active_variable_total;
  std::vector<pair_type> NamedValues;
  std::vector<name_kind_type> ParamKinds;

public:
  std::vector<int> ActiveSlots;
  inline OptimizableParams() : active_variable_total(0) {}
  virtual ~OptimizableParams() = default;
  inline bool has_active_vars() const { return active_variable_total > 0; }
  inline iterator find(const std::string& param_name)
  {
    return std::find_if(NamedValues.begin(), NamedValues.end(),
                        [&param_name](const auto& value) { return value.first == param_name; });
  }
  inline int optimizable_var_count() const { return active_variable_total; }
  inline const_iterator begin() const { return NamedValues.begin(); }
  inline const_iterator end() const { return NamedValues.end(); }
  inline iterator begin() { return NamedValues.begin(); }
  inline iterator end() { return NamedValues.end(); }
  inline size_type size() const { return NamedValues.size(); }
  inline int mirror_sign(int i) const { return ActiveSlots[i]; }

  int resolveSlot(const std::string& param_name) const;

  inline void setParamKind(int type)
  {
    std::vector<name_kind_type>::iterator kindIt(ParamKinds.begin()), kindEnd(ParamKinds.end());
    while (kindIt != kindEnd)
    {
      (*kindIt).second = type;
      kindIt++;
    }
  }

  inline int getParamKind(int i) const { return ParamKinds[i].second; }

  inline void collectParamKinds(std::vector<int>& types) const
  {
    auto kindCursor(ParamKinds.begin()), kindLimit(ParamKinds.end());
    types.resize(kindLimit - kindCursor);
    auto tit(types.begin());
    while (kindCursor != kindLimit)
      (*tit++) = (*kindCursor++).second;
  }

  inline int positionOf(const std::string& param_name) const
  {
    int loc = 0;
    while (loc != NamedValues.size())
    {
      if (NamedValues[loc].first == param_name)
        return loc;
      ++loc;
    }
    return -1;
  }

  inline void insert(const std::string& param_name, component_type v, bool enable = true, int type = GENERIC_P)
  {
    iterator loc = find(param_name);
    int entry_pos  = loc - NamedValues.begin();
    if (loc == NamedValues.end())
    {
      ActiveSlots.push_back(entry_pos);
      NamedValues.push_back(pair_type(param_name, v));
      ParamKinds.push_back(name_kind_type(param_name, type));
    }
    if (!enable)
      ActiveSlots[entry_pos] = -1;
  }

  inline component_type& operator[](const std::string& param_name)
  {
    iterator loc = find(param_name);
    if (loc == NamedValues.end())
    {
      ActiveSlots.push_back(-1);
      NamedValues.push_back(pair_type(param_name, 0));
      ParamKinds.push_back(name_kind_type(param_name, 0));
      return NamedValues.back().second;
    }
    return (*loc).second;
  }

  const std::string& name(int i) const { return NamedValues[i].first; }

  inline component_type operator[](int i) const { return NamedValues[i].second; }

  inline component_type& operator[](int i) { return NamedValues[i].second; }

  void clear();

  void mergeFrom(const OptimizableParams& input);

  void renumberSlots();

  void resolveSlot(const OptimizableParams& var_subset);

  int locateFirstSlotIn(const OptimizableParams& var_subset) const;

  void setSlotsIdentity();

  void print(std::ostream& os, int indentWidth = 0, bool showHeaderRow = false) const;

  void saveToArchive(const std::string& filename, simlib::h5io_store& output_archive) const;

  void loadFromArchive(const std::string& filename, simlib::h5io_store& hin);
};
}

#endif
