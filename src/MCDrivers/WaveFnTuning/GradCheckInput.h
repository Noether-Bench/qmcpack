
#ifndef SIMLIB_GRADCHECKINPUT_H
#define SIMLIB_GRADCHECKINPUT_H

#include "io/CoreData/xml_helpers.h"

namespace simlib
{

class GradCheckInput
{
public:
  GradCheckInput() {}
  void loadFromXmlNode(xmlNodePtr input_xml_node);

protected:
  bool param_dump_enabled_ = false;
  double diff_step_ = 1e-5;

public:
  bool param_dump_enabled() const { return param_dump_enabled_; }
  double get_diff_step() const { return diff_step_; }
};

}

#endif
