
#ifndef SIMLIB_MCDRIVERINTERFACE_H
#define SIMLIB_MCDRIVERINTERFACE_H

#include <string>
#include <vector>
#include <libxml/parser.h>
#include "MCDrivers/RunKinds.h"
#include "MCDrivers/FixedNodeBranch.h"
#include "MiscTools/DefaultRng.h"

namespace simlib
{
class MCHamiltonian;
class TrialWF;

class MCDriverInterface
{
public:
  using FullReal              = MCTraits::FullReal;
  virtual void run()                  = 0;
  virtual bool put(xmlNodePtr cur)    = 0;
  virtual void saveBlockRecord(int block) = 0;

  virtual void beginRunRecord(const std::string& attribute_name, const std::string& hdf_file_path, bool append) = 0;

  virtual void setMoveScheme(bool single_move)                   = 0;
  virtual void attachWalkers(std::vector<xmlNodePtr>& walker_xml_nodes)  = 0;
  virtual void attachTraces(xmlNodePtr traces_element)                 = 0;
  virtual void enableTraces(bool traces_enabled)           = 0;
  virtual void attachWalkerLogs(xmlNodePtr walker_log_element)            = 0;
  virtual void enableWalkerLogs(bool walker_log_enabled_) = 0;
  virtual void configureFromXml(xmlNodePtr cur)                    = 0;
  virtual MCRunType getRunKind()                         = 0;
  virtual std::string getEngineLabel()                     = 0;
  virtual unsigned long getDriverFlags()                   = 0;
  virtual ~MCDriverInterface() {}

protected:
  virtual const std::string& get_output_stem() const = 0;
};

}

#endif
