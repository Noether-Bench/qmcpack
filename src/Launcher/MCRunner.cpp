#include "MCRunner.h"
#include "DeviceRegistry.h"
#include "SpatialSets/ParticleSystemPool.h"
#include "MCWaveFunctions/PsiPool.h"
#include "MCHamiltonians/HamiltonianRegistry.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCHamiltonians/MCHamiltonian.h"
#include "Backends/CpuBackend/OutputRouter.h"
#include "MiscTools/StopWatch.h"
#include "MiscTools/TimerRegistry.h"
#include "MiscTools/ClockTracker.h"
#include "MCDrivers/MCDriverInterface.h"
#include "SpatialSets/Walkers/WalkerFileIO.h"
#include "SpatialSets/ElectronPlacer.h"
#include "ParticleCommon/RandomFiller.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "Transport/UniformAbortError.h"
#include "Threading/OmpSupport.h"
#include "Measurements/EstimatorInputBundle.h"
#include <memory>
#include <queue>
#include <cstring>
#include "hdf/WalkerFileFormat.h"
#include "CoreData/AttributeCollection.h"
#include "MiscTools/mc_run_state.h"
#include "MemoryReport.h"
#include "ConfigDefs.h"

#define STRINGIFY_TOKEN(arg) #arg
#define STRINGIFY_EXPANDED(arg) STRINGIFY_TOKEN(arg)

namespace simlib
{
MCRunner::MCRunner(MpiContext& c)
    : MpiContextHolder(c),
      MCRunBase(),
      particle_set_catalog_(std::make_unique<ParticleSystemPool>(mpiContext)),
      wavefunction_catalog_(std::make_unique<PsiPool>(project_descriptor_.getRuntimeSettings(), *particle_set_catalog_, mpiContext)),
      hamiltonian_catalog_(std::make_unique<HamiltonianRegistry>(*particle_set_catalog_, *wavefunction_catalog_, mpiContext)),
      mc_walker_config_(nullptr),
      is_first_mc_run_(true),
      walker_log_node_(NULL)
{
  mc_run_state.report_global_options(run_log());
  run_summary()
      << "\n  Built without MPI. Running in serial or with OMP threads." << std::endl
      << "\n  Total number of MPI ranks = " << CORE::GlobalMpiContext->size()
      << "\n  Number of MPI species_total      = " << mpiContext.getGroupCount()
      << "\n  MPI group ID              = " << mpiContext.getGroupIndex()
      << "\n  Number of ranks in group  = " << mpiContext.size()
      << "\n  Virtual node rank count   = " << mpiContext.getRanksPerVirtualNode()
      << "\n  Accelerators per rank     = " << DeviceRegistry::sharedInstance().getDeviceCount()
      << std::endl;

#pragma omp parallel
  {
    const int outer_tid = omp_get_thread_num();
    if (outer_tid == 0)
      run_summary() << "  OMP 1st level threads     = " << omp_get_num_threads() << std::endl;
#pragma omp parallel
    {
      const int inner_tid         = omp_get_thread_num();
      const int inner_num_threads = omp_get_num_threads();
      if (outer_tid == 0 && inner_tid == 0)
      {
        if (inner_num_threads == 1)
          run_summary() << "  OMP nested threading disabled or only 1 thread on the 2nd level" << std::endl;
        else
          run_summary() << "  OMP 2nd level threads     = " << inner_num_threads << std::endl;
      }
    }
  }
  run_summary() << "\n  ScalarKind used in this calculation, see definitions in the manual:"
                << "\n  ParentTable precision      = " << STRINGIFY_EXPANDED(CORE_PRECISION)
                << "\n  Full precision      = " << STRINGIFY_EXPANDED(CORE_PRECISION_FULL) << std::endl;

  DeviceRegistry::sharedInstance().reportBuildOption();

  if (project_descriptor_.hasImagPart())
    run_summary() << "  Complex assemble. MC_COMPLEX=ON" << std::endl;
  else
    run_summary() << "  Real assemble. MC_COMPLEX=OFF" << std::endl;

  run_summary() << "  Output verbosity = "
                << (outputControl.debugOutputEnabled()      ? "debug"
                        : outputControl.highOutputEnabled() ? "high"
                                                       : "low")
                << " (options: --verbosity=low|high|debug)" << std::endl;
  run_summary() << "  StopWatch level = " << getGlobalRegistry().get_timing_threshold_text()
                << " (options: --enable-driver_timers=none|coarse|medium|fine)" << std::endl;
  run_summary() << std::endl;

  write_memory_report("when MCSIM starts", run_summary());
  run_summary() << std::endl;
}

MCRunner::~MCRunner()
{
  for (auto& mcactionPair : mc_sections_)
    if (!mcactionPair.second)
      xmlFreeNode(mcactionPair.first);

  cached_driver_.reset();
}

void MCRunner::saveContinuationInput()
{
  if (!xml_document_stack_.empty())
  {
    std::string opt_xml_path(project_descriptor_.activeMainRoot());
    opt_xml_path.append(".cont.xml");
    run_log() << "\n========================================================="
              << "\n  A new xml input file : " << opt_xml_path << std::endl;
    xml_document_stack_.top()->write_walkers(opt_xml_path);
  }
}

bool MCRunner::loadWalkerSets(xmlXPathContextPtr xpath_handle)
{
  CoreXPathObject result("/job_root/mcwalkerset", xpath_handle);
  for (int conf_index = 0; conf_index < result.size(); conf_index++)
  {
    xmlNodePtr walker_node = result[conf_index];
    walker_config_nodes_.push_back(walker_node);
    walker_input_nodes_.push_back(walker_node);
  }
  if (result.size())
  {
    std::string shard_path;
    CoreAttributeSet a;
    a.add(shard_path, "file_prefix");
    a.add(shard_path, "href");
    a.add(shard_path, "src");
    a.put(result[result.size() - 1]);
    if (shard_path.size())
      RngManager::read(shard_path, mpiContext);
  }
  return true;
}

bool MCRunner::execute()
{
  StopWatch t0;
  if (xml_document_stack_.empty())
  {
    run_error_stream() << "No valid input file exists! Aborting MCRunner::execute" << std::endl;
    return false;
  }

  std::string simulationKind = "realspaceMC";
  {
    xmlNodePtr cur = xml_document_stack_.top()->getRootElement();
    CoreAttributeSet simAttributes;
    simAttributes.add(simulationKind, "type");
    simAttributes.add(simulationKind, "name");
    simAttributes.add(simulationKind, "method");
    simAttributes.put(cur);
  }

  WallTimer& t2 = allocGlobalTimer("Total", timing_level_coarse);
  t2.start();

  WallTimer& t3 = allocGlobalTimer("Startup", timing_level_coarse);
  t3.start();

  bool result_ok = checkProjectNode();
  if (!result_ok)
    throw UniformAbortError("MCRunner::execute. Input document does not contain valid objects");

  particle_set_catalog_->reset();
  summaryChannel.flush();
  logChannel.flush();
  run_log() << "  Initialization Execution time = " << std::setprecision(4) << t0.elapsed() << " secs" << std::endl;
  run_log() << "=========================================================\n";
  run_log() << " Summary of WalkerMC systems \n";
  run_log() << "=========================================================\n";
  particle_set_catalog_->get(run_log());
  hamiltonian_catalog_->get(run_log());
  CORE::GlobalMpiContext->syncRanks();
  t3.grid_end_value();
  if (mc_run_state.skip_sections)
  {
    run_log() << "  skip_sections == 1 : Skipping all WalkerMC and rounds elements " << std::endl;
    return true;
  }
  StopWatch t1;
  mc_run_state.mc_section_count = 0;
  StopMonitor<> stop_control(clock_tracker, project_descriptor_, "MCRunner", mpiContext);
  for (int qa = 0; qa < mc_sections_.size(); qa++)
  {
    if (clock_tracker.stopRequested())
      break;
    xmlNodePtr cur = mc_sections_[qa].first;
    std::string cname((const char*)cur->name);
    if (cname == "mc_stage" || cname == "optimize")
    {
      if (stop_control.pollStopRequest("runMCSection"))
        break;
      runMCSection(cur);
      mc_run_state.mc_section_count++;
    }
    else if (cname == "rounds")
    {
      mc_run_state.mc_section_count = 0;
      runIterationLoop(cur);
      mc_run_state.mc_section_count = 0;
    }
  }
  for (auto& mcactionPair : mc_sections_)
    if (!mcactionPair.second)
      xmlFreeNode(mcactionPair.first);

  mc_sections_.clear();
  t2.grid_end_value();
  run_log() << "  Total Execution time = " << std::setprecision(4) << t1.elapsed() << " secs" << std::endl;
  if (!is_root_rank())
    return true;

  xmlNodePtr old_walker_node = NULL;
  if (walker_config_nodes_.size())
    old_walker_node = walker_config_nodes_[0];
  for (int i = 1; i < walker_config_nodes_.size(); i++)
  {
    xmlUnlinkNode(walker_config_nodes_[i]);
    xmlFreeNode(walker_config_nodes_[i]);
  }
  walker_config_nodes_.clear();
  std::ostringstream rank_count_text, value_text;
  rank_count_text << mpiContext.size();
  WalkerFileFormat file_format_version;
  value_text << file_format_version[0] << " " << file_format_version[1];
  xmlNodePtr new_walker_node = xmlNewNode(NULL, (const xmlChar*)"mcwalkerset");
  xmlNewProp(new_walker_node, (const xmlChar*)"file_prefix", (const xmlChar*)project_descriptor_.activeMainRoot().c_str());
  xmlNewProp(new_walker_node, (const xmlChar*)"writer_count", (const xmlChar*)rank_count_text.str().c_str());
  xmlNewProp(new_walker_node, (const xmlChar*)"version", (const xmlChar*)value_text.str().c_str());
  xmlNewProp(new_walker_node, (const xmlChar*)"output_gathered", (const xmlChar*)"yes");
  if (old_walker_node == NULL)
  {
    xmlAddNextSibling(tail_input_node_, new_walker_node);
  }
  else
  {
    xmlReplaceNode(old_walker_node, new_walker_node);
    xmlFreeNode(old_walker_node);
  }
  saveContinuationInput();
  return true;
}

void MCRunner::runIterationLoop(xmlNodePtr cur)
{
  int loop_limit = 1;
  CoreAttributeSet a;
  a.add(loop_limit, "max");
  a.put(cur);
  mc_run_state.mc_section_count = 0;
  run_log() << "Loop execution max-interations = " << loop_limit << std::endl;
  LoopClock<> loop_clock;
  LoopGuard<> loop_stop_control(clock_tracker, project_descriptor_, "runIterationLoop", "rounds iteration", mpiContext);
  for (int iter = 0; iter < loop_limit; iter++)
  {
    if (loop_stop_control.pollStopRequest(loop_clock, iter))
      break;

    TimedScope<LoopClock<>> iteration_clock_guard(loop_clock);
    StopMonitor<> stop_control(clock_tracker, project_descriptor_, "runIterationLoop iteration " + std::to_string(iter),
                                     mpiContext);
    bool loop_aborted    = false;
    int mc_call_count = 0;
    forEachChild(cur, [&](const std::string& cname, const xmlNodePtr subtree_node) {
      if (loop_aborted || clock_tracker.stopRequested())
        return;
      if (cname == "mc_stage")
      {
        if (mc_call_count > 0 && stop_control.pollStopRequest("runMCSection in a rounds"))
          return;
        mc_call_count++;
        const bool result_ok = runMCSection(subtree_node, true);
        if (!result_ok)
        {
          run_warning() << "  Terminated rounds execution. A sub section returns false." << std::endl;
          loop_aborted = true;
          return;
        }
        mc_run_state.mc_section_count++;
      }
    });
    if (loop_aborted)
      break;
  }
  cached_driver_.reset(nullptr);
}

bool MCRunner::checkProjectNode()
{
  xmlXPathContextPtr validation_xpath = xml_document_stack_.top()->ensureXpathCtx();
  CoreXPathObject result("//project", validation_xpath);
  if (result.empty())
    run_warning() << "Project is not defined" << std::endl;
  else
  {
    project_descriptor_.put(result[0]);
  }
  run_summary() << std::endl;
  project_descriptor_.get(run_summary());
  run_summary() << std::endl;
  CoreXPathObject ham("//walker_hamiltonian", validation_xpath);
  if (ham.empty())
  {
    mc_run_state.build_from_density = true;
  }
  else
  {
    for (int i = 0; i < ham.size(); ++i)
    {
      xmlNodePtr cur = ham[i]->children;
      while (cur != NULL)
      {
        std::string attribute_name = "0";
        CoreAttributeSet a;
        a.add(attribute_name, "type");
        a.put(cur);
        if (attribute_name == "mpc" || attribute_name == "MPC")
        {
          mc_run_state.build_from_density = true;
        }
        cur = cur->next;
      }
    }
  }
  if (mc_run_state.build_from_density)
  {
    run_log() << "  Hamiltonian has MPC. Will read density if it is found." << std::endl << std::endl;
  }

  xmlNodePtr rptr = rng_control_.initialize(validation_xpath);
  xmlNodePtr cur   = xml_document_stack_.top()->getRootElement()->children;
  tail_input_node_ = NULL;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    bool node_ok = true;
    if (cname == "include")
    {
      const std::string included_path(readAttrString(cur, "href"));
      if (!included_path.empty())
      {
        bool result_ok = pushXmlDocument(included_path);
        if (result_ok)
        {
          node_ok = processSystemSection(xml_document_stack_.top()->getRootElement());
          popXmlDocument();
        }
        else
          throw UniformAbortError("Invalid XML document");
      }
      else
        throw UniformAbortError(R"(tag "include" must include an "href" attribute.)");
    }
    else if (cname == "mcsystem")
    {
      node_ok = processSystemSection(cur);
    }
    else if (cname == "init")
    {
      ElectronPlacer molecule_init(*particle_set_catalog_);
      molecule_init.put(cur);
    }
    else if (cname == "walkerlogs")
    {
      walker_log_node_ = cur;
    }
    else if (!readSystemObject(cname, cur))
    {
      mc_sections_.push_back(std::pair<xmlNodePtr, bool>(cur, true));
      node_ok = false;
    }
    if (node_ok)
      tail_input_node_ = cur;
    cur = cur->next;
  }

  if (particle_set_catalog_->empty())
    throw UniformAbortError("MCRunner::checkProjectNode. Illegal input. Missing particle set.");

  if (wavefunction_catalog_->empty())
    throw UniformAbortError("MCRunner::checkProjectNode. Illegal input. Missing wavefunction.");

  if (hamiltonian_catalog_->empty())
    throw UniformAbortError("MCRunner::checkProjectNode. Illegal input. Missing Hamiltonian.");

  particle_set_catalog_->apply_randomization();

  loadWalkerSets(validation_xpath);

  return true;
}

bool MCRunner::readSystemObject(const std::string& cname, xmlNodePtr cur)
{
  if (cname == "species_set")
    particle_set_catalog_->put(cur);
  else if (cname == "psi_setup")
    wavefunction_catalog_->put(cur);
  else if (cname == "walker_hamiltonian")
    hamiltonian_catalog_->put(cur);
  else
    return false;
  return true;
}

bool MCRunner::processSystemSection(xmlNodePtr cur)
{
  if (cur == NULL)
    return true;
  bool node_ok = false;
  xmlNodePtr parent_node = cur;
  cur                 = cur->children;
  while (cur != NULL)
  {
    std::string cname((const char*)cur->name);
    if (cname == "periodic_cell")
    {
      node_ok = true;
      particle_set_catalog_->readSupercellXML(cur);
    }
    else if (readSystemObject(cname, cur))
      node_ok = true;
    else if (!(cname == "measurements")) {
      mc_sections_.push_back(std::pair<xmlNodePtr, bool>(xmlCopyNode(cur, 1), false));
    } else {
      node_ok = true;
      if (estimator_config_)
        throw UniformAbortError(
            "MCRunner::checkProjectNode. Illegal Input, only one global <measurements> node is permitted");
      estimator_config_ = std::optional<EstimatorHubSpec>(std::in_place, cur);
    }
    cur = cur->next;
  }
  run_log().flush();
  return node_ok;
}

bool MCRunner::runMCDriver(xmlNodePtr cur, bool keep_driver)
{
  std::unique_ptr<MCDriverInterface> mc_driver;
  auto append_mode = false;

  if (keep_driver && cached_driver_)
    mc_driver = std::move(cached_driver_);
  else
  {
    MCDriverFactory driver_builder(project_descriptor_);
    MCDriverFactory::DriverSpec das = driver_builder.parseDriverSection(cur);
    mc_driver = driver_builder.createMCDriver(cur, das, estimator_config_, *mc_walker_config_, *particle_set_catalog_,
                                                *wavefunction_catalog_, *hamiltonian_catalog_, mpiContext);
    append_mode = das.append_mode;
  }

  if (mc_driver)
  {
    if (!is_first_mc_run_ && !append_mode)
      project_descriptor_.advance();

    mc_driver->beginRunRecord(project_descriptor_.activeMainRoot(), "", append_mode);
    mc_driver->attachWalkers(walker_input_nodes_);
    mc_driver->attachWalkerLogs(walker_log_node_);
    {
      ScopedWallTimer mc_run_timer(allocGlobalTimer(mc_driver->getEngineLabel(), timing_level_coarse));
      StopWatch run_clock;
      mc_driver->configureFromXml(cur);
      summaryChannel.flush();
      logChannel.flush();

      mc_driver->run();
      run_log() << "  " << mc_driver->getEngineLabel() << " Execution time = " << std::setprecision(4)
                << run_clock.elapsed() << " secs" << std::endl;
    }
    if (keep_driver)
      cached_driver_ = std::move(mc_driver);
    return true;
  }
  else
  {
    return false;
  }
}

bool MCRunner::runMCSection(xmlNodePtr cur, bool keep_driver)
{
  std::string target("e");
  std::string rng_check_flag("no");
  CoreAttributeSet a;
  a.add(target, "target");
  a.put(cur);
  if (mc_walker_config_ == nullptr)
    mc_walker_config_ = particle_set_catalog_->getWalkerConfig(target);
  bool result_ok = runMCDriver(cur, keep_driver);
  is_first_mc_run_   = false;
  return result_ok;
}

}

namespace simlib
{
MCRunBase::MCRunBase() = default;

MCRunBase::~MCRunBase()
{
  while (!xml_document_stack_.empty())
  {
    popXmlDocument();
  }
}

bool MCRunBase::read_arguments(const std::string& input_path)
{
  run_summary() << "  Input XML = " << input_path << std::endl;
  return pushXmlDocument(input_path);
}

bool MCRunBase::pushXmlDocument(const std::string& input_path)
{
  auto xml_document = std::make_unique<XmlDocument>();
  bool result_ok    = xml_document->read_arguments(input_path);
  if (!(result_ok))
    run_error_stream() << "File " << input_path << " is invalid" << std::endl;
  else
    xml_document_stack_.push(xml_document.release());
  return result_ok;
}

void MCRunBase::popXmlDocument()
{
  if (!xml_document_stack_.empty())
  {
    XmlDocument* xml_document = xml_document_stack_.top();
    delete xml_document;
    xml_document_stack_.pop();
  }
}

}

