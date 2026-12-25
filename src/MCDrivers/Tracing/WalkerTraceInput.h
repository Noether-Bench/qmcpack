#ifndef SIMLIB_WALKERTRACEINPUT_H
#define SIMLIB_WALKERTRACEINPUT_H

#include "Inputs/InputBlock.h"

namespace simlib
{

struct WalkerTraceInput : public InputBlock
{
  bool present;

  WalkerTraceInput() : WalkerTraceInput(NULL) {}

  WalkerTraceInput(xmlNodePtr cur)
  {
    block_name   = "walkerlogs";
    attributes     = {"sample_period", "particle_entry", "min", "max", "median", "ranked_selection", "verbose"};
    integer_keys       = {"sample_period"};
    boolean_keys          = {"particle_entry", "min", "max", "median", "ranked_selection", "verbose"};
    fallback_values = {{"sample_period", int(1)}, {"particle_entry", bool(false)}, {"min", bool(true)},     {"max", bool(true)},
                      {"median", bool(true)},  {"ranked_selection", bool(true)}, {"verbose", bool(false)}};
    present        = cur != NULL;
    if (present)
      loadFromXmlNode(cur);
  };
};

}
#endif
