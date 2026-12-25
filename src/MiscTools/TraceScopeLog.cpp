

#include "ConfigDefs.h"
#include "TraceScopeLog.h"

namespace simlib
{
void ScopeTracer::dumpXml(xmlNodePtr cur, bool recursive)
{
  if (cur == nullptr)
    return;
  run_debug() << R"(<input node=")" << (const char*)(cur->name) << '"';
  xmlAttrPtr att = cur->properties;
  while (att != nullptr)
  {
    run_debug() << "  " << (const char*)(att->name) << R"(=")" << (const char*)(att->children->content) << '"';
    att = att->next;
  }
  run_debug() << R"(/>\n)";
}

bool ScopeTracer::OutputEnabled = false;

}
