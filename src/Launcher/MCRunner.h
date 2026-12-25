

#ifndef SIMLIB_MCRUNNER_H
#define SIMLIB_MCRUNNER_H

#include "Transport/MpiContextHolder.h"
#include "MCDrivers/MCDriverFactory.h"
#include "ProjectInfo.h"
#include "CoreData/CoreElementBase.h"
#include "CoreData/XmlDocWrapper.h"
#include "RngManager.h"
#include <stack>

namespace simlib
{
class MCRunBase
{
public:
  MCRunBase();

  virtual ~MCRunBase();

  bool read_arguments(const std::string& input_path);

  virtual bool checkProjectNode() = 0;

  virtual bool execute() = 0;

protected:
  std::stack<XmlDocument*> xml_document_stack_;

  RngManager rng_control_;

  bool pushXmlDocument(const std::string& input_path);
  void popXmlDocument();
};
}

namespace simlib
{
class MCRunner : public MpiContextHolder, public MCRunBase
{
public:
  MCRunner(MpiContext& c);

  ~MCRunner() override;

  bool checkProjectNode() override;
  bool execute() override;

  const std::string& projectTitle() const { return project_descriptor_.projectTitle(); }

  ParticleSystemPool& particleSetCatalog() { return *particle_set_catalog_; }

private:
  ProjectInfo project_descriptor_;

  void saveContinuationInput();

  std::unique_ptr<ParticleSystemPool> particle_set_catalog_;

  std::unique_ptr<PsiPool> wavefunction_catalog_;

  std::unique_ptr<HamiltonianRegistry> hamiltonian_catalog_;

  WalkerPopulation* mc_walker_config_;

  std::optional<EstimatorHubSpec> estimator_config_;

  bool is_first_mc_run_;

  std::unique_ptr<MCDriverInterface> cached_driver_;

  std::vector<xmlNodePtr> walker_config_nodes_;

  std::vector<xmlNodePtr> walker_input_nodes_;

  xmlNodePtr walker_log_node_;

  xmlNodePtr trace_xml_node_;

  std::vector<std::pair<xmlNodePtr, bool>> mc_sections_;

  xmlNodePtr tail_input_node_;

  bool runMCDriver(xmlNodePtr cur, bool keep_driver);

  bool loadWalkerSets(xmlXPathContextPtr cur);

  bool processSystemSection(xmlNodePtr cur);
  bool readSystemObject(const std::string& cname, xmlNodePtr cur);

  void runIterationLoop(xmlNodePtr cur);

  bool runMCSection(xmlNodePtr cur, bool keep_driver = false);
};
}
#endif
