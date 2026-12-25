
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include "ConfigDefs.h"
#include "Transport/MpiContext.h"
#include "Transport/UniformAbortError.h"
#include "Backends/CpuBackend/OutputRouter.h"
#include "DeviceRegistry.h"
#include "Launcher/LaunchOptions.h"
#include "Launcher/MCRunner.h"
#include "MiscTools/TraceScopeLog.h"
#include "MiscTools/TimerRegistry.h"
#include "MiscTools/mc_run_state.h"
#include "Threading/OmpSupport.h"

void write_host_info(MpiContext& comm, XmlDocument& doc, xmlNodePtr root);

int main(int arg_count, char** arg_values)
{
  using namespace simlib;
  try
  {
    LaunchOptions options;
    options.read_arguments(arg_count, arg_values);
    if (options.is_info_request())
    {
      if (CORE::GlobalMpiContext->rank() == 0)
        options.print_banner(std::cout);
      CORE::GlobalMpiContext.reset();
      return 0;
    }

    if (options.get_trace_enabled())
      ScopeTracer::activateProgressOutput();

    if (options.get_timing_enabled() && !options.get_timing_level().empty())
      getGlobalRegistry().set_timer_cutoff(options.get_timing_level());

    if (options.get_log_level().has_value())
      outputControl.setLogLevel(*options.get_log_level());

    setupMCState(options, *CORE::GlobalMpiContext, mc_run_state);

    MpiContext same_host_comm{CORE::GlobalMpiContext->makeNodeComm()};
    DeviceRegistry::initSharedInstance(same_host_comm.rank(), same_host_comm.size());

    const auto& inputs = options.get_input_files();

    std::unique_ptr<MpiContext> subgroup_comm;
    if (inputs.size() > 1 || options.get_virtual_ranks().has_value())
    {
      const int group_ranks = options.get_virtual_ranks().value_or(CORE::GlobalMpiContext->getRanksPerVirtualNode());
      subgroup_comm              = std::make_unique<MpiContext>(CORE::GlobalMpiContext->splitIntoGroups(inputs.size(), group_ranks));
      if (inputs.size() > 1)
        mc_run_state.configureEnsembleJobSuffix(subgroup_comm->getGroupIndex(), subgroup_comm->getGroupCount());
    }

    MpiContext& mcComm          = subgroup_comm ? *subgroup_comm : *CORE::GlobalMpiContext;
    const std::string& input_label = inputs.size() > 1 ? inputs[mcComm.getGroupIndex()] : inputs[0];

    if (mcComm.rank() != 0)
      outputControl.muteOutput();
    else if(inputs.size() > 1)
    {
      const std::string fn =
          input_label.substr(0, input_label.size() - 4) + mc_run_state.ensemble_file_tag() + ".mc_stage";
      summaryChannel.sendToFile(fn);
      logChannel.shareStreamWith(summaryChannel);
      errorChannel.shareStreamWith(summaryChannel);
    }

    run_log() << "  Input file(s): ";
    for (int k = 0; k < inputs.size(); ++k)
      run_log() << inputs[k] << " ";
    run_log() << std::endl;

    auto mc_stage = std::make_unique<MCRunner>(mcComm);

    try
    {
      if (!mc_stage->read_arguments(input_label))
        throw UniformAbortError("main(). Input invalid.");

      if (!mc_stage->execute())
        throw UniformAbortError("main(). WalkerMC execution failed.");
    }
    catch (const UniformAbortError& ue)
    {
      std::ostringstream msg;
      if (inputs.size() > 1)
        msg << "Ensemble job " << mcComm.getGroupIndex() << ", input file " << input_label << ": ";
      else
        msg << "Input file " << input_label << ": ";
      msg << ue.what();
      mcComm.syncAndAbort(msg.str());
    }

    XmlDocument timerReportDoc;
    timerReportDoc.createDoc("resources");
    write_host_info(mcComm, timerReportDoc, timerReportDoc.getRootElement());
    getGlobalRegistry().write_timer_report(mcComm, timerReportDoc, timerReportDoc.getRootElement());
    mc_stage->particleSetCatalog().output_particle_system_info(timerReportDoc, timerReportDoc.getRootElement());
    if (CORE::GlobalMpiContext->rank() == 0)
    {
      timerReportDoc.write_walkers(mc_stage->projectTitle() + ".info.xml");
    }
    getGlobalRegistry().print(mcComm);

    mc_stage.reset();
  }
  catch (const UniformAbortError& ue)
  {
    CORE::GlobalMpiContext->syncAndAbort("Global parallel scope: " + std::string(ue.what()));
  }
  catch (const std::exception& e)
  {
    RUN_ABORT("Global rank " + std::to_string(CORE::GlobalMpiContext->rank()) + " Unhandled Exception: " + e.what());
  }
  catch (...)
  {
    RUN_ABORT("Global rank " + std::to_string(CORE::GlobalMpiContext->rank()) +
              " Unhandled Exception (not derived from std::exception)");
  }

  CORE::GlobalMpiContext->syncRanks();

  if (CORE::GlobalMpiContext->rank() == 0)
    std::cout << std::endl << "MCSIM execution completed successfully" << std::endl;

  CORE::GlobalMpiContext.reset();
  return 0;
}

void write_host_info(MpiContext& comm, XmlDocument& doc, xmlNodePtr root)
{
  xmlNodePtr host_info_node = doc.appendNode(root, "host_info_node");

  auto mpi_enabled = false;
  doc.appendNode(host_info_node, "mpi", mpi_enabled);

  auto openmp_enabled = false;
  openmp_enabled = true;
  doc.appendNode(host_info_node, "openmp_threads", omp_get_max_threads());
  doc.appendNode(host_info_node, "openmp", openmp_enabled);
}
