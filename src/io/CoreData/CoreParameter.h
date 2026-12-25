

#ifndef CORE_PARAMETER_H
#define CORE_PARAMETER_H

#include <stdexcept>
#include "CoreData/CoreElementBase.h"
#include "CpuBackend/OutputRouter.h"
#include "StringHelpers.hpp"


enum class TagPolicy
{
  MAY_OMIT,
  REQUIRED,
  OBSOLETE,
  RETIRED,
  UNSUPPORTED
};

inline void validateTagStatus(const std::string& tag_label, TagPolicy status)
{
  if (status == TagPolicy::RETIRED)
  {
    std::ostringstream msg;
    msg << "Input tag \"" << tag_label << "\" has been deleted. Please remove it from the input file!" << std::endl;
    throw std::runtime_error(msg.str());
  }
  else if (status == TagPolicy::UNSUPPORTED)
  {
    std::ostringstream msg;
    msg << "Input tag \"" << tag_label << "\" is not supported. Please remove it from the input file!" << std::endl;
    throw std::runtime_error(msg.str());
  }
  else if (status == TagPolicy::OBSOLETE)
    simlib::run_warning() << "Input tag \"" << tag_label
                               << "\" has been deprecated and will be deleted in the next release!" << std::endl;
}


template<class T>
class CoreParameter : public CoreElementBase
{
  T& parsed_object_;
  std::vector<T> allowed_values_;
  xmlNodePtr xml_elem_;
  TagPolicy tag_status_;

  void validateCandidates()
  {
    if (allowed_values_.size() > 1 &&
        std::find(allowed_values_.begin(), allowed_values_.end(), parsed_object_) == allowed_values_.end())
    {
      std::ostringstream msg;
      msg << "Input tag \"" << objectLabel << "\" value \"" << parsed_object_ << "\" is not valid. Candidate values are : ";
      for (const auto& value : allowed_values_)
        msg << " \"" << value << "\"";
      msg << std::endl;
      throw std::runtime_error(msg.str());
    }
  }

public:
  CoreParameter(T& a,
                 const std::string& attribute_name,
                 std::vector<T>&& valid_options = {},
                 TagPolicy status                  = TagPolicy::MAY_OMIT)
      : CoreElementBase(attribute_name.c_str()),
        parsed_object_(a),
        allowed_values_(std::move(valid_options)),
        xml_elem_(NULL),
        tag_status_(status)
  {
    if (status != TagPolicy::REQUIRED && !allowed_values_.empty())
      parsed_object_ = allowed_values_[0];
  }

  inline bool get(std::ostream& os) const override
  {
    os << "<run_option name=\"" << objectLabel << "\">" << parsed_object_ << "</run_option>" << std::endl;
    return true;
  }

  inline bool put(xmlNodePtr cur) override
  {
    validateTagStatus(objectLabel, tag_status_);
    xml_elem_ = cur;
    loadArrayContent(parsed_object_, cur);
    validateCandidates();
    return true;
  }


  inline bool put(std::istream& is) override
  {
    validateTagStatus(objectLabel, tag_status_);
    is >> parsed_object_;
    validateCandidates();
    return true;
  }

  bool add(xmlNodePtr parent) override
  {
    if (!xml_elem_)
    {
      xml_elem_ = xmlNewChild(parent, parent->ns, (const xmlChar*)"run_option", NULL);
      xmlNewProp(xml_elem_, (const xmlChar*)"name", (const xmlChar*)(objectLabel.c_str()));
      setNodeContent(parsed_object_, xml_elem_);
    }
    return true;
  }

  inline void assignNamedValue(T x) { parsed_object_ = x; }

  inline void reset() override { setNodeContent(parsed_object_, xml_elem_); }
};

template<>
class CoreParameter<bool> : public CoreElementBase
{
  bool& parsed_object_;
  std::vector<bool> allowed_values_;
  xmlNodePtr xml_elem_;
  TagPolicy tag_status_;

public:
  CoreParameter(bool& a,
                 const std::string& attribute_name,
                 std::vector<bool>&& valid_options = {},
                 TagPolicy status                     = TagPolicy::MAY_OMIT)
      : CoreElementBase(attribute_name.c_str()),
        parsed_object_(a),
        allowed_values_(std::move(valid_options)),
        xml_elem_(NULL),
        tag_status_(status)
  {
    if (!allowed_values_.empty())
      parsed_object_ = allowed_values_[0];
  }

  inline bool get(std::ostream& os) const override
  {
    os << "<run_option name=\"" << objectLabel << "\"> " << (parsed_object_ ? "yes" : "no") << " </run_option>" << std::endl;
    return true;
  }

  inline bool put(xmlNodePtr cur) override
  {
    validateTagStatus(objectLabel, tag_status_);
    xml_elem_ = cur;
    const XmlNodeText ac(cur);
    std::istringstream stream(ac);
    return put(stream);
  }

  inline void assignNamedValue(bool x) { parsed_object_ = x; }

  inline bool put(std::istream& is) override
  {
    validateTagStatus(objectLabel, tag_status_);
    std::string raw_input_text;
    is >> raw_input_text;
    std::string token_lower = simlib::lowercaseCopy(raw_input_text);

    if (token_lower == "yes" || token_lower == "true")
      parsed_object_ = true;
    else if (token_lower == "no" || token_lower == "false")
      parsed_object_ = false;
    else if (raw_input_text.empty())
      throw std::runtime_error(objectLabel + " requires a single value input.");
    else
      throw std::runtime_error(objectLabel + " only local_accepted_moves 'yes'/'no'/'true'/'false' but the input value is '" +
                               raw_input_text + "'.");

    std::string unused_pad;
    is >> unused_pad;
    if (!unused_pad.empty())
      throw std::runtime_error(objectLabel + " only local_accepted_moves a single value input.");
    return true;
  }

  bool add(xmlNodePtr parent) override
  {
    if (!xml_elem_)
    {
      xml_elem_ = xmlNewChild(parent, parent->ns, (const xmlChar*)"run_option", NULL);
      xmlNewProp(xml_elem_, (const xmlChar*)"name", (const xmlChar*)(objectLabel.c_str()));
      setNodeContent(parsed_object_, xml_elem_);
    }
    return true;
  }

  inline void reset() override { setNodeContent(parsed_object_, xml_elem_); }
};
#endif
