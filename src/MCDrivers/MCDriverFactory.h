

#ifndef SIMLIB_MC_DRIVER_FACTORY_H
#define SIMLIB_MC_DRIVER_FACTORY_H
#include <bitset>
#include <string>

#include "CoreData/CoreElementBase.h"
#include "MCDrivers/RunKinds.h"
#include "MCDrivers/Population/WalkerPool.h"
#include "SpatialSets/ParticleSystemPool.h"
#include "Measurements/EstimatorHubSpec.h"

class MpiContext;

namespace simlib
{
class WalkerPopulation;
class MCDriverInterface;
class PsiPool;
class HamiltonianRegistry;
class ProjectInfo;
class EstimatorHubBlocked;

class MCDriverFactory
{
public:
  struct DriverSpec
  {
    std::bitset<MC_MODE_MAX> task_flags;
    bool append_mode            = false;
    bool profiling_enabled      = false;
    std::string traces_option     = "none";
    std::string walker_log_option = "none";
    MCRunType selected_run_kind    = MCRunType::PLACEHOLDER;
  };

  MCDriverFactory(const ProjectInfo& project_info);


  DriverSpec parseDriverSection(xmlNodePtr cur) const;

  std::unique_ptr<MCDriverInterface> createMCDriver(xmlNodePtr cur,
                                                      DriverSpec& das,
                                                      const std::optional<EstimatorHubSpec>& emi,
                                                      WalkerPopulation& mc_system,
                                                      ParticleSystemPool& particle_set_registry,
                                                      PsiPool& wave_function_registry,
                                                      HamiltonianRegistry& hamiltonian_registry,
                                                      MpiContext& comm) const;

private:
  static void validateMultiWalkerMoveMode(MCRunType run_kind, const std::string& move_scheme);

  const ProjectInfo& project_info_;
};
}
#endif
