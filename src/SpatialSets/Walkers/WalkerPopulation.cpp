

#include "WalkerPopulation.h"
#include "SpatialSets/ParticleCommon/RandomFiller.h"
#include "Transport/MpiContext.h"
#include "Transport/CollectiveOps.h"
#include "MiscTools/IterHelpers.h"
#include "SpatialSets/FarField/FourierDensity.h"
#include "SpatialSets/Walkers/WalkerCheckpointWriter.h"
#include "SpatialSets/Walkers/WalkerSnapshot.h"
#include "hdf/h5io_slab_io.h"
#include "hdf/WalkerFileFormat.h"
#include <map>

namespace simlib
{
WalkerPopulation::WalkerPopulation(const CellGeometry& cell_spec, const PositionStoreKind kind)
    : ParticleSystem(cell_spec, kind), SingleMoveReady(false), ScopeMode(Scope_Walker)
{}

WalkerPopulation::WalkerPopulation(const WalkerPopulation& mcw)
    : ParticleSystem(mcw), SingleMoveReady(false), ScopeMode(Scope_Walker)
{
  draw_total.dropAllSamples();
  draw_total.setSampleCapacity(mcw.getSampleCapacity());
  assignWalkerOffsets(mcw.getRankBoundaries());
  PropertyStore = mcw.PropertyStore;
}

WalkerPopulation::~WalkerPopulation() = default;

void WalkerPopulation::resize(int walkerTotal, int particleTotal)
{
  if (TotalCount && replica_list_.size())
    run_warning() << "WalkerPopulation::resize cleans up the walker list." << std::endl;
  const int prev_count = getLiveWalkerCount();
  ParticleSystem::resize(unsigned(particleTotal));
  ReplicaConfigurations::resize(walkerTotal, TotalCount);
  if (prev_count == 0)
    for (auto& current_walker : replica_list_)
    {
      current_walker->R     = R;
      current_walker->spin_moves = spin_moves;
    }
}

void WalkerPopulation::setSampleCount(int n)
{
  draw_total.dropAllSamples();
  draw_total.setSampleCapacity(n);
}

void WalkerPopulation::readSampleInto(ParticleSystem& particle_set, size_t iw) const { draw_total.readSampleInto(particle_set, iw); }

void WalkerPopulation::populateWalkers(int n)
{
  const int prev_count = getLiveWalkerCount();
  ReplicaConfigurations::populateWalkers(n, TotalCount);
  if (prev_count == 0)
    for (auto& current_walker : replica_list_)
    {
      current_walker->R     = R;
      current_walker->spin_moves = spin_moves;
    }
}

void WalkerPopulation::sample(iterator it, WorkFloatType tau_inverse)
{
  throw std::runtime_error("WalkerPopulation::sample obsolete");
}

void WalkerPopulation::reinitWalkerProps(int copyCount)
{
  int m(PropertyTable.size());
  run_log() << "  Resetting Properties of the walkers " << copyCount << " x " << m << std::endl;
  try
  {
    PropertyStore.resize(copyCount, m);
  }
  catch (std::domain_error& de)
  {
    run_error_stream() << de.what() << '\n'
                << "This is likely because some object has attempted to add walker properties\n"
                << " in excess of WALKER_PROP_CAPACITY.\n"
                << "assemble with cmake ... -DWALKER_MAX_PROPERTIES=at_least_properties_required" << std::endl;
    RUN_ABORT("Fatal Exception");
  }

  for (auto& walker : replica_list_)
  {
    walker->reshapeProps(copyCount, m);
    walker->BranchWeight = 1.0;
  }
}

void WalkerPopulation::archiveEnsemble() { archiveEnsemble(replica_list_.begin(), replica_list_.end()); }

void WalkerPopulation::archiveEnsemble(iterator first, iterator last)
{
  for (; first != last; first++)
  {
    draw_total.pushSample(WalkerSnapshot(**first));
  }
}

void WalkerPopulation::restoreEnsemble()
{
  using WP     = WalkerSlots::SlotIndex;
  int usable_samples = std::min(draw_total.getSampleCapacity(), draw_total.getSampleCount());
  if (draw_total.empty() || usable_samples == 0)
    return;
  SampleConfig_t::PropertyTable_t prop(1, PropertyTable.size(), 1, WP::PROPERTY_CAP);
  replica_list_.resize(usable_samples);
  for (int i = 0; i < usable_samples; ++i)
  {
    auto current_walker = std::make_unique<SampleConfig_t>(TotalCount);
    current_walker->PropertyStore.copy(prop);
    draw_total.sampleAt(i).copyToWalker(*current_walker);
    replica_list_[i] = std::move(current_walker);
  }
  draw_total.dropAllSamples();
}

bool WalkerPopulation::writeEnsemble(std::vector<WalkerPopulation*>& donor_sets,
                                         HDFWalkerWriter& out,
                                         const std::string& shard_path,
                                         int np,
                                         int blockNumber)
{
  ReplicaConfigurations gathered_walkers;
  for (auto* walker_conf : donor_sets)
  {
    const auto& stack_view(walker_conf->viewSampleStack());
    const size_t available_samples = std::min(walker_conf->getSampleCapacity(), walker_conf->historyLength());
    for (int j = 0; j < available_samples; ++j)
    {
      const auto& sample     = stack_view.sampleAt(j);
      const size_t particles_per_walker = sample.getParticleCount();
      auto current_walker           = std::make_unique<SampleConfig_t>(particles_per_walker);
      sample.copyToWalker(*current_walker);
      gathered_walkers.push_back(std::move(current_walker));
    }
  }
  const int w = gathered_walkers.getLiveWalkerCount();
  if (w == 0)
    return false;

  std::vector<int> walker_prefix_sum(np + 1, 0);
  for (int ip = 0; ip < np; ++ip)
    walker_prefix_sum[ip + 1] = walker_prefix_sum[ip] + w;
  gathered_walkers.assignWalkerOffsets(walker_prefix_sum);
  out.write_walkers(gathered_walkers, shard_path, blockNumber);
  return true;
}

int WalkerPopulation::getSampleCapacity() const { return draw_total.getSampleCapacity(); }

void WalkerPopulation::restoreEnsemble(std::vector<WalkerPopulation*>& donor_sets, bool clear_source)
{
  using WP = WalkerSlots::SlotIndex;
  std::vector<int> off(donor_sets.size() + 1, 0);
  for (int i = 0; i < donor_sets.size(); ++i)
  {
    off[i + 1] = off[i] + std::min(donor_sets[i]->getSampleCapacity(), donor_sets[i]->historyLength());
  }
  int walker_sum = off.back();
  if (walker_sum)
  {
    SampleConfig_t::PropertyTable_t prop(1, PropertyTable.size(), 1, WP::PROPERTY_CAP);
    while (replica_list_.size())
      pop_back();
    replica_list_.resize(walker_sum);
    for (int i = 0; i < donor_sets.size(); ++i)
    {
      SampleStore& stack_view(donor_sets[i]->viewSampleStack());
      for (int j = 0, iw = off[i]; iw < off[i + 1]; ++j, ++iw)
      {
        auto current_walker = std::make_unique<SampleConfig_t>(TotalCount);
        current_walker->PropertyStore.copy(prop);
        stack_view.sampleAt(j).copyToWalker(*current_walker);
        replica_list_[iw] = std::move(current_walker);
      }
      if (clear_source)
        donor_sets[i]->dropAllSamples();
    }
  }
}

void WalkerPopulation::dropAllSamples() { draw_total.dropAllSamples(); }

}
