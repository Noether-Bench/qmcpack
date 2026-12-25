

#include "TrialWaveOptimizerInput.h"
#include "io/CoreData/xml_helpers.h"


namespace simlib
{
void TrialWaveOptimizerInput::loadFromXmlNode(xmlNodePtr input_xml_node)
{
  XmlParamTable xml_parameters;
  xml_parameters.add(opt_cohort_size_, "opt_crowd_size");
  xml_parameters.add(opt_num_cohorts_, "opt_num_cohorts");
  xml_parameters.put(input_xml_node);

  opt_child_list_ = input_xml_node->children;

  xmlNodePtr cur = input_xml_node->children;
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));
    if (cname.find("optimize") < cname.size())
    {
      const std::string att(readAttrString(cur, "method"));
      if (!att.empty())
        opt_strategy_ = att;
      opt_child_list_ = cur;
    }
    cur = cur->next;
  }
}

}
