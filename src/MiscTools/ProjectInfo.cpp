

#include "ProjectInfo.h"
#include "CpuBackend/hostinfo.h"
#include "CoreData/XmlParamTable.h"
#include "Transport/UniformAbortError.h"
#include "StringHelpers.hpp"
#include "MiscTools/mc_run_state.h"

namespace simlib
{

ProjectInfo::ProjectInfo(const std::string& new_title, ProjectInfo::DriverMode driver_mode)
    : project_id_(new_title),
      host_name_("none"),
      run_date_("none"),
      job_index_(0),
      xml_node_(NULL),
      time_budget_(360000),
      driver_mode_(driver_mode),
      runtime_settings_(ComputeConfig())
{
  if (project_id_.empty())
    project_id_ = currentTimestamp("%Y%m%dT%H%M");
  reset();
}

ProjectInfo::ProjectInfo(ProjectInfo::DriverMode driver_mode) : ProjectInfo("", driver_mode) {}

bool ProjectInfo::get(std::ostream& os) const
{
  os << "  Project = " << project_id_ << "\n";
  os << "  date    = " << currentTimestamp("%Y-%m-%d %H:%M:%S %Z\n");
  os << "  host    = " << host_name_ << "\n";
  return true;
}

bool ProjectInfo::put(std::istream& is)
{
  std::string t1;
  while (!is.eof())
  {
    if (isdigit(t1[0]))
      job_index_ = atoi(t1.c_str());
    is >> t1;
    if (t1 == "index_text")
      is >> job_index_;
    else if (t1 == "host")
      is >> host_name_;
    else if (t1 == "date")
      is >> run_date_;
    else
      project_id_ = t1;
  }
  reset();
  return true;
}

void ProjectInfo::advance()
{
  job_index_++;
  reset();
}

void ProjectInfo::rewind()
{
  if (job_index_ > 0)
    job_index_--;
  reset();
}

void ProjectInfo::reset()
{
  std::string index_text = std::to_string(job_index_);
  if (index_text.size() < 3)
    index_text.insert((!(job_index_ < 0) ? (0) : (1)), 3 - index_text.size(), '0');
  output_root_ = project_id_ + mc_run_state.ensemble_file_tag() + ".s" + index_text;
  std::stringstream s;
  s << job_index_ + 1;
  if (xml_node_)
    xmlSetProp(xml_node_, (const xmlChar*)"index_text", (const xmlChar*)(s.str().c_str()));
}


bool ProjectInfo::put(xmlNodePtr cur)
{
  xml_node_   = cur;
  project_id_ = readAttrString(cur, "id");
  const std::string index_attr(readAttrString(cur, "index_text"));
  if (!index_attr.empty())
    job_index_ = std::stoi(index_attr);

  std::string driver_mode_str;
  XmlParamTable m_input_set;
  m_input_set.add(time_budget_, "max_seconds");
  m_input_set.add(driver_mode_str, "driver_mode");
  m_input_set.put(cur);

  if (!driver_mode_str.empty())
    driver_mode_ = lookupDriverMode(driver_mode_str);

  cur = cur->xmlChildrenNode;
  while (cur != NULL)
  {
    std::string cname((const char*)(cur->name));
    if (cname == "host")
    {
      host_name_ = localNodeName();
      const XmlNodeText xml_text_writer(host_name_);
      xml_text_writer.writeNodeText(cur);
    }
    if (cname == "date")
    {
      run_date_ = currentTimestamp();
      const XmlNodeText xml_text_writer(run_date_);
      xml_text_writer.writeNodeText(cur);
    }
    cur = cur->next;
  }
  if (host_name_ == "none")
  {
    host_name_ = localNodeName();
    xmlNewChild(xml_node_, xml_node_->ns, (const xmlChar*)"host", (const xmlChar*)(host_name_.c_str()));
  }
  if (run_date_ == "none")
  {
    run_date_ = currentTimestamp();
    xmlNewChild(xml_node_, xml_node_->ns, (const xmlChar*)"date", (const xmlChar*)(run_date_.c_str()));
  }
  reset();
  return true;
}

const std::string& ProjectInfo::projectTitle() const noexcept { return project_id_; }

const std::string& ProjectInfo::activeMainRoot() const noexcept { return output_root_; }

int ProjectInfo::getSeriesOrdinal() const noexcept { return job_index_; }

int ProjectInfo::getTimeBudget() const noexcept { return time_budget_; }

ProjectInfo::DriverMode ProjectInfo::activeDriverVersion() const noexcept { return driver_mode_; }

bool ProjectInfo::hasImagPart() const noexcept { return runtime_settings_.complex_valued; }

const ComputeConfig& ProjectInfo::getRuntimeSettings() const noexcept { return runtime_settings_; }

ProjectInfo::DriverMode ProjectInfo::lookupDriverMode(const std::string& enum_member)
{
  std::string enum_lookup_key(lowercaseCopy(enum_member));
  try
  {
    return enum_name_table.at(enum_lookup_key);
  }
  catch (std::out_of_range& lookup_failure)
  {
    throw UniformAbortError("bad_enum_tag_value: " + enum_lookup_key);
  }
}

}
