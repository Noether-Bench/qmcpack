

#ifndef SIMLIB_PROJECTINFO_H__
#define SIMLIB_PROJECTINFO_H__

#include <unordered_map>
#include "CoreData/xml_helpers.h"
#include "MiscTools/ComputeConfig.h"

namespace simlib
{
class ProjectInfo
{
public:
  enum class DriverMode
  {
    SEQUENTIAL,
    MULTI_WALKER
  };

private:
  inline static const std::unordered_map<std::string, DriverMode> enum_name_table{{"is_legacy",
                                                                                              DriverMode::SEQUENTIAL},
                                                                                             {"multi_walker",
                                                                                              DriverMode::MULTI_WALKER},
                                                                                             {"walker_driver",
                                                                                              DriverMode::MULTI_WALKER}

  };

public:
  ProjectInfo(const std::string& new_title = "", DriverMode de = DriverMode::MULTI_WALKER);
  explicit ProjectInfo(DriverMode de);

  bool get(std::ostream& os) const;
  bool put(std::istream& is);
  bool put(xmlNodePtr cur);

  void advance();

  void rewind();

  const std::string& projectTitle() const noexcept;

  const std::string& activeMainRoot() const noexcept;


  int getSeriesOrdinal() const noexcept;

  int getTimeBudget() const noexcept;

  DriverMode activeDriverVersion() const noexcept;

  bool hasImagPart() const noexcept;

  const ComputeConfig& getRuntimeSettings() const noexcept;

private:
  static DriverMode lookupDriverMode(const std::string& enum_member);
  void reset();


  std::string project_id_;

  std::string host_name_;

  std::string run_date_;

  std::string output_root_;

  int job_index_;

  xmlNodePtr xml_node_;

  int time_budget_;

  DriverMode driver_mode_;

  ComputeConfig runtime_settings_;
};
}

#endif
