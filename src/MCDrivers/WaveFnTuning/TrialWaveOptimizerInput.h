

#ifndef SIMLIB_TRIALWAVEOPTIMIZERINPUT_H
#define SIMLIB_TRIALWAVEOPTIMIZERINPUT_H

#include "CoreData/XmlParamTable.h"

namespace simlib
{
class TrialWaveOptimizerInput
{
public:
  TrialWaveOptimizerInput() {}
  void loadFromXmlNode(xmlNodePtr input_xml_node);

protected:
  int opt_cohort_size_ = 1;
  int opt_num_cohorts_ = 0;

  std::string opt_strategy_;

  xmlNodePtr opt_child_list_;

public:
  int get_opt_cohort_size() const { return opt_cohort_size_; }
  int get_opt_num_cohorts() const { return opt_num_cohorts_; }

  const std::string& get_opt_strategy() const { return opt_strategy_; }


};


}

#endif
