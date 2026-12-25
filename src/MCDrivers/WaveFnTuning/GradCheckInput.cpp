
#include "GradCheckInput.h"
#include "io/CoreData/XmlParamTable.h"

namespace simlib
{
void GradCheckInput::loadFromXmlNode(xmlNodePtr input_xml_node)
{
  XmlParamTable param;
  param.add(param_dump_enabled_, "output_param_file", {false});
  param.add(diff_step_, "finite_diff_delta");
  param.put(input_xml_node);
}


}
