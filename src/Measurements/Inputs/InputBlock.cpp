
#include "InputBlock.h"
#include "Transport/UniformAbortError.h"
#include "StringHelpers.hpp"
#include "MiscTools/text_helpers.h"

namespace simlib
{

void InputBlock::init(const std::unordered_map<std::string, std::any>& initial_inputs)
{
  for (auto& [name, value] : initial_inputs)
    storeAnyValue(name, value);

  fillFallbacks();

  verifyRequiredInputs();
}

void InputBlock::registerNested(const std::string& tag,
                                    std::function<std::any(xmlNodePtr cur, std::string& result_key)> component_factory)
{
  nested_builders_[tag] = component_factory;
}

template<typename T>
void InputBlock::storeInputValue(const std::string& name, const T& value)
{
  if (has(name) && !allowsRepeat(name))
    throw UniformAbortError("Input is invalid  " + block_name + " contains " + name +
                                  " node with duplicate name!");

  if (!allowsRepeat(name))
    stored_values_[name] = value;
  else
  {
    if (has(name))
      std::any_cast<std::vector<T>&>(stored_values_[name]).push_back(value);
    else
      stored_values_[name] = std::vector<T>{value};
  }
}

void InputBlock::storeAnyValue(const std::string& name, const std::any& value)
{
  try
  {
    if (isStringField(name) || isEnumField(name))
      storeInputValue(name, std::any_cast<std::string>(value));
    else if (isStringList(name))
      storeInputValue(name, std::any_cast<std::vector<std::string>>(value));
    else if (isRealList(name))
      storeInputValue(name, std::any_cast<std::vector<WorkFloat>>(value));
    else if (isBooleanField(name))
      storeInputValue(name, std::any_cast<bool>(value));
    else if (isIntegerField(name))
      storeInputValue(name, std::any_cast<int>(value));
    else if (isRealField(name))
      storeInputValue(name, std::any_cast<WorkFloat>(value));
    else if (isPositionField(name))
      storeInputValue(name, std::any_cast<SpatialLocation>(value));
    else
    {
      std::stringstream error;
      error << "InputBlock::set_from_value name " << name << " in " << block_name << " does not have a type\n";
      throw UniformAbortError(error.str());
    }
  }
  catch (...)
  {
    std::throw_with_nested(UniformAbortError("std::any_cast failed in storeAnyValue for name:" + name));
  }
}

void InputBlock::applyNested(const std::string& node_tag, const xmlNodePtr xml_element_node)
{
  assert(nested_builders_.find(node_tag) != nested_builders_.end());
  std::string result_key;
  std::any value = nested_builders_[node_tag](xml_element_node, result_key);

  storeInputValue(result_key, value);
}

[[noreturn]] void InputBlock::loadFromStreamCustom(const std::string& node_tag,
                                                    const std::string& name,
                                                    std::istringstream& raw_stream)
{
  throw UniformAbortError("derived class must provide handleCustom method if custom parameters are used");
}

void InputBlock::loadFromXmlNode(xmlNodePtr cur)
{
  assert(cur != nullptr);
  std::string block_tag{lowercaseCopy(xmlStrToChars(cur->name))};
  std::string block_mode(lowercaseCopy(readAttrString(cur, "method")));
  std::string block_kind(lowercaseCopy(readAttrString(cur, "type")));
  std::string block_name_attribute(lowercaseCopy(readAttrString(cur, "name")));
  std::string lowered_block_name{lowercaseCopy(block_name)};

  auto matchesBlockName = [&block_name            = block_name,
                           &block_name_aliases = block_name_aliases](auto& candidate_tag) {
    std::string lowered_block_name{lowercaseCopy(block_name)};
    if (candidate_tag == lowered_block_name)
      return true;
    if (block_name_aliases.size() > 0)
      return std::any_of(block_name_aliases.begin(), block_name_aliases.end(),
                         [&candidate_tag](auto& alias_candidate) {
                           std::string lowered_alias{lowercaseCopy(alias_candidate)};
                           return candidate_tag == lowered_alias;
                         });
    return false;
  };

  if (!(matchesBlockName(block_tag) || matchesBlockName(block_mode) || matchesBlockName(block_kind) ||
        matchesBlockName(block_name_attribute)))
  {
    std::stringstream error;
    error << "Input is invalid \"" << lowered_block_name << "\" does not match a defined input node!";
    throw UniformAbortError(error.str());
  }

  scanAttributes(cur, "", {"type"});
  xmlNodePtr xml_element_node = cur->xmlChildrenNode;
  while (xml_element_node != NULL)
  {
    std::string node_tag{lowercaseCopy(xmlStrToChars(xml_element_node->name))};
    std::string name(lowercaseCopy(readAttrString(xml_element_node, "name")));
    if (name.size() < 1)
      name = node_tag;

    if (isNestedTag(node_tag))
    {
      applyNested(node_tag, xml_element_node);
    }
    else if (isCustomField(node_tag))
    {
      std::istringstream stream(XmlNodeText{xml_element_node});
      loadFromStreamCustom(node_tag, name, stream);
    }
    else if (node_tag == "run_option" || isValueTag(node_tag))
    {
      if (node_tag == "run_option")
        node_tag = name;
      else
        name = node_tag;
      if (!isValueTag(node_tag))
      {
        std::stringstream error;
        error << "InputBlock::loadFromXmlNode name " << name << " is not a parameter of " << block_name << "\n";
        throw UniformAbortError(error.str());
      }

      std::istringstream stream(XmlNodeText{xml_element_node});
      parseStreamInput(name, stream);
      scanAttributes(xml_element_node, name, {"name"});
    }
    else if (node_tag != "text")
    {
      std::stringstream error;
      error << "InputBlock::loadFromXmlNode node name " << node_tag << " is not handled by InputBlock subtype " << block_name
            << "\n";
      throw UniformAbortError(error.str());
    }
    xml_element_node = xml_element_node->next;
  }

  fillFallbacks();

  verifyRequiredInputs();
}

void InputBlock::parseStreamInput(const std::string& name, std::istringstream& raw_stream)
{
  const auto reportBadValue = [&] { throw UniformAbortError("Invalid value for " + name + " in " + block_name); };
  const auto storeNumberFromStream = [&](auto value) {
    if (!(raw_stream >> value) || !(raw_stream >> std::ws).eof())
      reportBadValue();
    storeInputValue(name, value);
  };
  const auto parseStrictReal = [&](const std::string& value) {
    std::istringstream real_reader(value);
    WorkFloat parsed_real;
    if (!(real_reader >> parsed_real) || !real_reader.eof())
      reportBadValue();
    return parsed_real;
  };

  if (isStringField(name) || isEnumField(name))
  {
    std::string value;
    raw_stream >> value;
    storeInputValue(name, value);
  }
  else if (isStringList(name))
  {
    std::vector<std::string> string_items;
    for (std::string value; raw_stream >> value;)
      string_items.push_back(value);
    storeInputValue(name, string_items);
  }
  else if (isRealList(name))
  {
    std::vector<WorkFloat> parsed_reals;
    for (std::string value; raw_stream >> value;)
      parsed_reals.push_back(parseStrictReal(value));
    storeInputValue(name, parsed_reals);
  }
  else if (isBooleanField(name))
  {
    std::string raw_token;
    raw_stream >> raw_token;
    bool value = raw_token == "yes" || raw_token == "true" || raw_token == "1";
    storeInputValue(name, value);
  }
  else if (isIntegerField(name))
    storeNumberFromStream(int{});
  else if (isRealField(name))
    storeNumberFromStream(WorkFloat{});
  else if (isPositionField(name))
  {
    SpatialLocation value;
    std::string token;
    for (WorkFloat& axis_coord : value)
    {
      if (!(raw_stream >> token))
        reportBadValue();
      axis_coord = parseStrictReal(token);
    }
    if (raw_stream >> token)
      reportBadValue();
    storeInputValue(name, value);
  }
  else
  {
    std::stringstream error;
    error << "InputBlock::set_from_stream name " << name << " in " << block_name << " does not have a type\n";
    throw UniformAbortError(error.str());
  }
}

[[noreturn]] std::any InputBlock::resolveEnumChoice(const std::string& tag) const
{
  throw UniformAbortError("derived class must provide resolveEnumChoice method if enum parameters are used");
}

void InputBlock::scanAttributes(xmlNodePtr cur,
                                  const std::string& owner_tag,
                                  const std::vector<std::string>& skipped_attributes)
{
  xmlAttrPtr att = cur->properties;
  while (att != NULL)
  {
    std::string name{lowercaseCopy(xmlStrToChars(att->name))};
    std::string scoped_attr_name{((owner_tag.size() > 0 && owner_tag != "run_option") ? (owner_tag + "::") : "") +
                               name};

    if (std::any_of(skipped_attributes.begin(), skipped_attributes.end(), [&name](auto& dnc) { return name == dnc; }))
    {
      att = att->next;
      continue;
    }

    if (!isKnownAttribute(scoped_attr_name))
    {
      std::stringstream error;
      error << "InputBlock::loadFromXmlNode name " << name << " is not an attribute of " << block_name << "\n";
      throw UniformAbortError(error.str());
    }
    std::istringstream stream(xmlStrToChars(att->children->content));
    if (isCustomField(name))
      loadFromStreamCustom(owner_tag, scoped_attr_name, stream);
    else
      parseStreamInput(scoped_attr_name, stream);
    att = att->next;
  }
}

void InputBlock::fillFallbacks()
{
  for (auto& [name, fallback_value] : fallback_values)
    if (!has(name))
      storeAnyValue(name, fallback_value);
}

void InputBlock::verifyRequiredInputs()
{
  for (auto& name : required)
    if (!has(name))
    {
      std::stringstream error;
      error << "InputBlock::check_valid required variable " << name << " in " << block_name
            << " has not been assigned\n";
      throw UniformAbortError(error.str());
    }
  validateSectionFields();
};

void InputBlock::print_report(std::ostream& out) const
{
  out << "\n" << block_name;
  for (auto& [name, value] : stored_values_)
  {
    out << "\n  " << name << " = ";
    if (isStringField(name))
      out << std::any_cast<std::string>(value);
    else if (isBooleanField(name))
      out << std::any_cast<bool>(value);
    else if (isIntegerField(name))
      out << std::any_cast<int>(value);
    else if (isRealField(name))
      out << std::any_cast<WorkFloat>(value);
  }
  out << "\n\n";
}

void InputBlock::print_report() const { print_report(run_log()); }

std::any InputBlock::resolveEnumAny(const std::string& enum_category,
                                     const std::string& enum_member,
                                     const std::unordered_map<std::string, std::any>& enum_lookup_table)
{
  std::string enum_lookup_key(lowercaseCopy(enum_category + "-" + enum_member));
  try
  {
    return enum_lookup_table.at(enum_lookup_key);
  }
  catch (std::out_of_range& lookup_failure)
  {
    std::throw_with_nested(UniformAbortError("bad_enum_tag_value: " + enum_lookup_key));
  }
}

}
