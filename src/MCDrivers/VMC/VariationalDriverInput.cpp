
#include "VariationalDriverInput.h"

namespace simlib
{
VariationalDriverInput::VariationalDriverInput(bool drift_enabled) : drift_enabled_(drift_enabled) {}

void VariationalDriverInput::loadFromXmlNode(xmlNodePtr node)
{
  XmlParamTable option_table;
  std::string drift_enabled;
  option_table.add(drift_enabled, "drift_moves", {"yes", "no"});
  option_table.add(drift_enabled, "drift_enabled", {"yes", "no"});
  option_table.add(draw_count_, "draw_total");
  option_table.put(node);

  drift_enabled_ = drift_enabled == "yes";
  if (drift_enabled_)
    run_log() << "  Random walking with drift" << std::endl;
  else
    run_log() << "  Random walking without drift" << std::endl;
}

std::ostream& operator<<(std::ostream& out_stream, const VariationalDriverInput& printable_input) { return out_stream; }

}
