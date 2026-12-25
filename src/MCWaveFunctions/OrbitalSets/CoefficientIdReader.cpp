
#include "CoefficientIdReader.h"
#include "CoreData/XmlTextAccess.h"

namespace simlib
{
std::string readCoefficientId(xmlNodePtr cur)
{
  xmlNodePtr coef_node = cur->xmlChildrenNode;
  while (coef_node != NULL)
  {
    std::string cname((const char*)coef_node->name);
    if (cname == "expansion_weights_tag")
      return readAttrString(coef_node, "id");
    coef_node = coef_node->next;
  }
  return "";
}
}
