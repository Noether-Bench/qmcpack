
#ifndef SIMLIB_VARIATIONAL_DRIVER_INPUT_H
#define SIMLIB_VARIATIONAL_DRIVER_INPUT_H

#include "ConfigDefs.h"
#include "CoreData/XmlParamTable.h"

namespace simlib
{
class VariationalDriverInput
{
public:
  using IndexInteger             = MCTraits::IndexInteger;
  using WorkFloatType              = MCTraits::WorkFloatType;
  using HighPrecisionReal = MCTraits::FullReal;
  VariationalDriverInput(){};
  VariationalDriverInput(bool drift_enabled);
  void loadFromXmlNode(xmlNodePtr input_xml_node);

protected:
  bool drift_enabled_    = true;
  IndexInteger draw_count_ = -1;

public:
  bool get_use_log_grad() const { return drift_enabled_; }
  IndexInteger get_draw_count() const { return draw_count_; }

  friend std::ostream& operator<<(std::ostream& out_stream, const VariationalDriverInput& printable_input);
};

extern std::ostream& operator<<(std::ostream& out_stream, const VariationalDriverInput& printable_input);

}
#endif
