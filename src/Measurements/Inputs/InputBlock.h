#ifndef SIMLIB_INPUT_BLOCK_H
#define SIMLIB_INPUT_BLOCK_H

#include <typeinfo>
#include <any>
#include <stdexcept>
#include <exception>
#include <functional>
#include <unordered_set>
#include <unordered_map>

#include "ConfigDefs.h"
#include "CoreData/XmlParamTable.h"
#include "Collections/CoreContainers/FixedVector.h"

#include "Transport/UniformAbortError.h"

namespace simlib
{

class InputBlock
{
public:
  using WorkFloat     = MCTraits::FullReal;
  using SpatialLocation = typename MCTypes<WorkFloat, CORE_DIM>::PointVec;

  InputBlock()                                     = default;
  InputBlock(const InputBlock& other)            = default;
  InputBlock& operator=(const InputBlock& other) = default;

protected:


  std::string block_name;

  std::vector<std::string> block_name_aliases;

  std::unordered_set<std::string> attributes;
  std::unordered_set<std::string> value_tags;
  std::unordered_set<std::string> nested_tags;
  std::unordered_set<std::string> required;
  std::unordered_set<std::string> multiple;
  std::unordered_set<std::string> strings;
  std::unordered_set<std::string> string_list_keys;
  std::unordered_set<std::string> real_list_keys;
  std::unordered_set<std::string> boolean_keys;
  std::unordered_set<std::string> integer_keys;
  std::unordered_set<std::string> real_keys;
  std::unordered_set<std::string> position_keys;
  std::unordered_set<std::string> custom_keys;
  std::unordered_set<std::string> enum_keys;
  std::unordered_map<std::string, std::any> fallback_values;
  std::unordered_map<std::string, std::function<std::any(xmlNodePtr cur, std::string& result_key)>> nested_builders_;
  std::unordered_map<std::string, std::any> stored_values_;

public:
  bool has(const std::string& name) const { return stored_values_.find(name) != stored_values_.end(); }

  template<typename T>
  T get(const std::string& name) const
  {
    if constexpr (std::is_enum<T>::value)
    {
      std::any enum_as_any = resolveEnumChoice(name);
      return std::any_cast<T>(enum_as_any);
    }
    else
    {
      try
      {
        return std::any_cast<T>(stored_values_.at(name));
      }
      catch (...)
      {
        std::throw_with_nested(UniformAbortError("Could not access value with name " + name));
      }
    }
  }

  template<typename T>
  bool setIfPresent(T& var, const std::string& tag)
  {
    if (has(tag))
    {
      var = get<T>(tag);
      return true;
    }
    else
      return false;
  }

  void loadFromXmlNode(xmlNodePtr cur);

  void init(const std::unordered_map<std::string, std::any>& initial_inputs);

  template<typename ENUM_KIND>
  static std::string reverseEnumLookup(ENUM_KIND enum_candidate,
                                               const std::unordered_map<std::string, std::any>& enum_lookup_table)
  {
    std::string found_label = "not found";
    for (const auto& enum_entry : enum_lookup_table)
    {
      if (enum_entry.second.type() == typeid(decltype(enum_candidate)) &&
          enum_candidate == std::any_cast<decltype(enum_candidate)>(enum_entry.second))
      {
        found_label = enum_entry.first;
        break;
      }
    }
    return found_label;
  }

protected:
  void scanAttributes(xmlNodePtr cur, const std::string& owner_tag, const std::vector<std::string>& skipped_attributes);
  using NestedHandler = std::function<std::any(xmlNodePtr cur, std::string& nested_key)>;
  void registerNested(const std::string& tag, NestedHandler nested_handler);

  virtual void validateSectionFields() {}
  [[noreturn]] virtual std::any resolveEnumChoice(const std::string& tag) const;

  [[noreturn]] virtual void loadFromStreamCustom(const std::string& node_tag,
                                                const std::string& name,
                                                std::istringstream& raw_stream);

  static std::any resolveEnumAny(const std::string& enum_category,
                                const std::string& enum_member,
                                const std::unordered_map<std::string, std::any>& enum_lookup_table);

protected:
  void print_report() const;
  void print_report(std::ostream& out) const;

private:
  bool isKnownAttribute(const std::string& name) const { return attributes.find(name) != attributes.end(); }
  bool isNestedTag(const std::string& name) const { return nested_tags.find(name) != nested_tags.end(); }
  bool isValueTag(const std::string& name) const { return value_tags.find(name) != value_tags.end(); }
  bool isMandatory(const std::string& name) const { return required.find(name) != required.end(); }
  bool allowsRepeat(const std::string& name) const { return multiple.find(name) != multiple.end(); }
  bool isEnumField(const std::string& name) const { return enum_keys.find(name) != enum_keys.end(); }
  bool isStringField(const std::string& name) const { return strings.find(name) != strings.end(); }
  bool isStringList(const std::string& name) const { return string_list_keys.find(name) != string_list_keys.end(); }
  bool isRealList(const std::string& name) const { return real_list_keys.find(name) != real_list_keys.end(); }
  bool isBooleanField(const std::string& name) const { return boolean_keys.find(name) != boolean_keys.end(); }
  bool isIntegerField(const std::string& name) const { return integer_keys.find(name) != integer_keys.end(); }
  bool isRealField(const std::string& name) const { return real_keys.find(name) != real_keys.end(); }
  bool isPositionField(const std::string& name) const { return position_keys.find(name) != position_keys.end(); }
  bool isCustomField(const std::string& name) const { return custom_keys.find(name) != custom_keys.end(); }
  bool has_fallback(const std::string& name) const { return fallback_values.find(name) != fallback_values.end(); }

  void fillFallbacks();

  void parseStreamInput(const std::string& name, std::istringstream& raw_stream);

  void storeAnyValue(const std::string& name, const std::any& raw_stream);

  template<typename T>
  void storeInputValue(const std::string& name, const T& value);

  void applyNested(const std::string& node_tag, const xmlNodePtr xml_element_node);

  void verifyRequiredInputs();
};


}
#endif
