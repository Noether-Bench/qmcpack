
#include <algorithm>
#include <functional>
#include <stdexcept>

#include "TrialWF.h"
#include "WorkspacePool.h"
#include "MiscTools/IterHelpers.h"
#include "Threading/ThreadQuery.hpp"
#include "type_traits/CoerceToReal.h"
#include "NanDetector.h"
#include "Determinantal/SlaterWfComponent.h"
#include "Determinantal/SlaterExpansionBase.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"

namespace simlib
{
typedef enum
{
  VALUE_TIMER = 0,
  VDL_TIMER,
  COMMIT_TIMER,
  NONLOCAL_RATIO_TIMER,
  REBUILD_TIMER,
  WALKER_IO_TIMER,
  PARAM_DERIVATIVE_TIMER,
  GROUP_SETUP_TIMER,
  TIMER_STRIDE
} TimerKind;

static const std::vector<std::string> timer_suffixes{"V",         "VGL",    "taken_moves", "NLratio",
                                               "rebuild_state", "buffer", "param_derivs", "preparegroup"};

static TimerLabelList_t<TimerKind> build_timer_names(std::string_view objectLabel)
{
  TimerLabelList_t<TimerKind> timer_entries;
  std::string prefix = std::string("WaveFunction:").append(objectLabel).append("::");
  for (std::size_t i = 0; i < timer_suffixes.size(); ++i)
    timer_entries.push_back({static_cast<TimerKind>(i), prefix + timer_suffixes[i]});
  return timer_entries;
}

TrialWF::TrialWF(const ComputeConfig& runtime_settings, const std::string_view attribute_name, bool tasking_enabled)
    : runtime_settings_(runtime_settings),
      stored_xml_(NULL),
      orbital_map_(std::make_shared<OrbitalByName>()),
      objectLabel(attribute_name),
      BufferOffset(0),
      BufferOffset_scalar(0),
      PhaseAngle(0.0),
      PhaseChange(0.0),
      log_magnitude_(0.0),
      tasking_enabled_(tasking_enabled),
      TRIAL_WF_timers_(getGlobalRegistry(), build_timer_names(attribute_name), timer_level_mid)
{
  if (timer_suffixes.size() != TIMER_STRIDE)
    throw std::runtime_error("TrialWF::TrialWF mismatched timer enum_keys and timer_suffixes");
}

TrialWF::~TrialWF()
{
  if (stored_xml_ != NULL)
    xmlFreeNode(stored_xml_);
}

std::unique_ptr<TrialWF> TrialWF::makeReplica(ParticleSystem& tqp) const
{
  auto copied_instance                 = std::make_unique<TrialWF>(runtime_settings_, objectLabel, tasking_enabled_);
  copied_instance->BufferOffset        = BufferOffset;
  copied_instance->BufferOffset_scalar = BufferOffset_scalar;
  for (int i = 0; i < Z.size(); ++i)
    copied_instance->attachGroupComponent(Z[i]->makeReplica(tqp));
  return copied_instance;
}

const ORBITALSet& TrialWF::getOrbitalSetByName(const std::string& name) const
{
  auto set_it = orbital_map_->find(name);
  if (set_it == orbital_map_->end())
    throw std::runtime_error("ORBITALSet " + name + " cannot be found!");
  return *set_it->second;
}

RefList<SlaterWfComponent> TrialWF::findSlaterDetComponents() const
{
  RefList<SlaterWfComponent> refs;
  for (auto& axis_coord : Z)
    if (auto* slater_det_ptr = dynamic_cast<SlaterWfComponent*>(axis_coord.get()); slater_det_ptr)
      refs.push_back(*slater_det_ptr);
  return refs;
}

RefList<SlaterExpansionBase> TrialWF::findMultiDetComponents() const
{
  RefList<SlaterExpansionBase> refs;
  for (auto& axis_coord : Z)
    if (axis_coord->hasMultipleDeterminants())
      refs.push_back(static_cast<SlaterExpansionBase&>(*axis_coord));
  return refs;
}

void TrialWF::printGradientLaplacian(ParticleSystem::ParticleDerivVec& G, ParticleSystem::ParticleSecondDeriv& L, std::string tag)
{
  std::ostringstream o;
  o << "---  reporting " << tag << std::endl << "  ---" << std::endl;
  for (int iat = 0; iat < L.size(); iat++)
    o << "index: " << std::fixed << iat << std::scientific << "   G: " << G[iat][0] << "  " << G[iat][1] << "  "
      << G[iat][2] << "   L: " << L[iat] << std::endl;
  o << "---  end  ---" << std::endl;
  std::cout << o.str();
}

void TrialWF::collectLogValues(std::vector<WorkFloatType>& component_log_values)
{
  component_log_values.resize(Z.size(), 0);
  for (int i = 0; i < Z.size(); i++)
  {
    component_log_values[i] = std::real(Z[i]->get_cached_log());
  }
}

void TrialWF::collectPhases(std::vector<WorkFloatType>& phase_out)
{
  phase_out.resize(Z.size(), 0);
  for (int i = 0; i < Z.size(); i++)
  {
    phase_out[i] = std::imag(Z[i]->get_cached_log());
  }
}

void TrialWF::declareWalkerFields(ParticleSystem& P, StateBufferType& buf)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[WALKER_IO_TIMER]);
  BufferOffset        = buf.current();
  BufferOffset_scalar = buf.get_scalar_cursor();
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[WALKER_IO_TIMER + TIMER_STRIDE * i]);
    Z[i]->declareWalkerFields(P, buf);
  }
  buf.add(PhaseAngle);
  buf.add(log_magnitude_);
}

void TrialWF::debugValidateBufferSpace(StateBufferType& buffer)
{
#ifndef NDEBUG
  if (buffer.size() < buffer.current() + buffer.get_scalar_cursor() * sizeof(FullReal))
  {
    std::ostringstream overflow_report;
    overflow_report << "On thread:" << Threading::currentThreadId<>() << "  buf_list[iw].get().size():" << buffer.size()
                   << " < buf_list[iw].get().current():" << buffer.current()
                   << " + buf.get_scalar_cursor():" << buffer.get_scalar_cursor()
                   << " * sizeof(FullReal):" << sizeof(FullReal) << '\n';
    throw std::runtime_error(overflow_report.str());
  }
#endif
}

TrialWF::WorkFloatType TrialWF::packToBuffer(ParticleSystem& P, StateBufferType& buf, bool fullrecompute)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[WALKER_IO_TIMER]);
  P.G = 0.0;
  P.L = 0.0;
  buf.rewind(BufferOffset, BufferOffset_scalar);
  LogPsiValue log_amplitude(0.0);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[WALKER_IO_TIMER + TIMER_STRIDE * i]);
    log_amplitude += Z[i]->packToBuffer(P, buf, fullrecompute);
  }

  G = P.G;
  L = P.L;

  log_magnitude_  = std::real(log_amplitude);
  PhaseAngle = std::imag(log_amplitude);
  buf.put(PhaseAngle);
  buf.put(log_magnitude_);
  debugValidateBufferSpace(buf);
  return log_magnitude_;
}

void TrialWF::readStateFromBuffer(ParticleSystem& P, StateBufferType& buf)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[WALKER_IO_TIMER]);
  buf.rewind(BufferOffset, BufferOffset_scalar);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[WALKER_IO_TIMER + TIMER_STRIDE * i]);
    Z[i]->readStateFromBuffer(P, buf);
  }
  buf.get(PhaseAngle);
  buf.get(log_magnitude_);
  debugValidateBufferSpace(buf);
}

bool TrialWF::put(xmlNodePtr cur) { return true; }

RefListWithHead<PsiPart> TrialWF::gatherComponentRefs(
    const RefListWithHead<TrialWF>& wavefunction_batch,
    int id)
{
  RefListWithHead<PsiPart> component_ref_list(*wavefunction_batch.getHead().Z[id]);
  component_ref_list.reserve(wavefunction_batch.size());
  for (TrialWF& wf : wavefunction_batch)
    component_ref_list.push_back(*wf.Z[id]);
  return component_ref_list;
}

template<typename OP>
void TrialWF::forEachComponentBatch(const RefListWithHead<TrialWF>& wavefunction_batch, int timer_kind, OP&& op)
{
  auto& wf_head = wavefunction_batch.getHead();
  for (int i = 0; i < wf_head.Z.size(); i++)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[timer_kind + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    op(*wf_head.Z[i], component_ref_list);
  }
}

void TrialWF::accumulateComponentLogs()
{
  for (const auto& part : Z)
  {
    const LogPsiValue& component_log = part->get_cached_log();
    log_magnitude_ += std::real(component_log);
    PhaseAngle += std::imag(component_log);
  }
}

std::vector<PsiPart*> TrialWF::gatherComponentPtrs(const OwnedPtrList<TrialWF>& g, int id)
{
  std::vector<PsiPart*> COMPONENT_ptr_list;
  COMPONENT_ptr_list.reserve(g.size());
  for (auto& WF : g)
    COMPONENT_ptr_list.push_back(WF->Z[id].get());
  return COMPONENT_ptr_list;
}

namespace
{
RefList<ParticleSystem::ParticleDerivVec> gatherGradientRefs(
    const RefListWithHead<TrialWF>& wavefunction_batch)
{
  RefList<ParticleSystem::ParticleDerivVec> gradient_ref_list;
  for (TrialWF& wf : wavefunction_batch)
    gradient_ref_list.push_back(wf.G);
  return gradient_ref_list;
}

RefList<ParticleSystem::ParticleSecondDeriv> gatherLaplacianRefs(
    const RefListWithHead<TrialWF>& wavefunction_batch)
{
  RefList<ParticleSystem::ParticleSecondDeriv> laplacian_ref_list;
  for (TrialWF& wf : wavefunction_batch)
    laplacian_ref_list.push_back(wf.L);
  return laplacian_ref_list;
}

/// whether a PsiPart enters a ratio restricted to the given filter
bool selectedByFilter(const PsiPart& part, TrialWF::ComponentFilter ct)
{
  return ct == TrialWF::ComponentFilter::ALL ||
      (part.isAntisymmetric() && ct == TrialWF::ComponentFilter::FERMION_ONLY) ||
      (!part.isAntisymmetric() && ct == TrialWF::ComponentFilter::NON_FERMION_ONLY);
}
} // namespace

void TrialWF::attachGroupComponent(std::unique_ptr<PsiPart>&& new_component)
{
  std::string attribute_name = new_component->classIdentifier();
  if (!new_component->displayName().empty())
    attribute_name += ":" + new_component->displayName();

  if (new_component->isAntisymmetric())
    run_log() << "  Added a fermionic PsiPart " << attribute_name << std::endl;

  for (auto& suffix : timer_suffixes)
    COMPONENT_timers_.push_back(allocGlobalTimer(attribute_name + "::" + suffix));

  Z.emplace_back(std::move(new_component));
}

void TrialWF::setupGroup(ParticleSystem& P, int ig)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[GROUP_SETUP_TIMER]);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[GROUP_SETUP_TIMER + TIMER_STRIDE * i]);
    Z[i]->setupGroup(P, ig);
  }
}

void TrialWF::batch_setupGroup(const RefListWithHead<TrialWF>& wavefunction_batch,
                                        const RefListWithHead<ParticleSystem>& particle_sets,
                                        int ig)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[GROUP_SETUP_TIMER]);
  forEachComponentBatch(wavefunction_batch, GROUP_SETUP_TIMER,
                        [&](PsiPart& part, const RefListWithHead<PsiPart>& component_ref_list) {
                          part.batch_setupGroup(component_ref_list, particle_sets, ig);
                        });
}

void TrialWF::registerResources(WorkspacePool& resource_bundle) const
{
  for (int i = 0; i < Z.size(); ++i)
    Z[i]->registerResources(resource_bundle);

  if (trial_wf_fast_deriv_)
    TrialWFDerivEvaluator::registerResources(resource_bundle);
}

void TrialWF::borrowResource(WorkspacePool& resource_bundle,
                                        const RefListWithHead<TrialWF>& wavefunction_batch)
{
  auto& wf_head = wavefunction_batch.getHead();

  for (int i = 0; i < wf_head.Z.size(); ++i)
  {
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    wf_head.Z[i]->borrowResource(resource_bundle, component_ref_list);
  }

  if (wf_head.trial_wf_fast_deriv_)
  {
    RefListWithHead<TrialWFDerivEvaluator> fast_deriv_wrapper_list(*wf_head.trial_wf_fast_deriv_);
    for (int iw = 0; iw < wavefunction_batch.size(); ++iw)
    {
      if (!wavefunction_batch[iw].trial_wf_fast_deriv_)
        throw std::runtime_error(
            "TrialWF::borrowResource: the leader has a TrialWFDerivEvaluator but walker " +
            std::to_string(iw) + " does not.");
      fast_deriv_wrapper_list.push_back(*wavefunction_batch[iw].trial_wf_fast_deriv_);
    }
    wf_head.trial_wf_fast_deriv_->borrowResource(resource_bundle, fast_deriv_wrapper_list);
  }
}

void TrialWF::returnResource(WorkspacePool& resource_bundle,
                                        const RefListWithHead<TrialWF>& wavefunction_batch)
{
  auto& wf_head = wavefunction_batch.getHead();

  for (int i = 0; i < wf_head.Z.size(); ++i)
  {
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    wf_head.Z[i]->returnResource(resource_bundle, component_ref_list);
  }

  if (wf_head.trial_wf_fast_deriv_)
  {
    RefListWithHead<TrialWFDerivEvaluator> fast_deriv_wrapper_list(*wf_head.trial_wf_fast_deriv_);
    for (int iw = 0; iw < wavefunction_batch.size(); ++iw)
    {
      if (wavefunction_batch[iw].trial_wf_fast_deriv_)
        fast_deriv_wrapper_list.push_back(*wavefunction_batch[iw].trial_wf_fast_deriv_);
    }
    wf_head.trial_wf_fast_deriv_->returnResource(resource_bundle, fast_deriv_wrapper_list);
  }
}

void TrialWF::batch_commitOrRevertFullMove(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                                         const std::vector<bool>& accept_flags)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[REBUILD_TIMER]);
  constexpr WorkFloatType cnil(0);
  const auto gradient_ref_list(gatherGradientRefs(wavefunction_batch));
  const auto laplacian_ref_list(gatherLaplacianRefs(wavefunction_batch));

  for (int iw = 0; iw < wavefunction_batch.size(); ++iw)
    if (!accept_flags[iw])
    {
      const int particle_population = particle_sets[iw].particleCount();
      gradient_ref_list[iw].get().resize(particle_population);
      laplacian_ref_list[iw].get().resize(particle_population);
      gradient_ref_list[iw].get()       = cnil;
      laplacian_ref_list[iw].get()       = cnil;
      wavefunction_batch[iw].log_magnitude_  = cnil;
      wavefunction_batch[iw].PhaseAngle = cnil;
    }

  auto& trial_components = wf_head.Z;
  const int wf_component_total             = trial_components.size();
  for (int i = 0; i < wf_component_total; ++i)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    trial_components[i]->batch_commitOrRevertFullMove(component_ref_list, particle_sets, gradient_ref_list, laplacian_ref_list, accept_flags);
  }

  for (int iw = 0; iw < wavefunction_batch.size(); ++iw)
    if (!accept_flags[iw])
    {
      ParticleSystem& particle_set      = particle_sets[iw];
      TrialWF& twf = wavefunction_batch[iw];
      twf.accumulateComponentLogs();
      particle_set.G = twf.G;
      particle_set.L = twf.L;
    }
}

void TrialWF::rebuild_state(const ParticleSystem& P)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[REBUILD_TIMER]);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    Z[i]->rebuild_state(P);
  }
}

void TrialWF::batch_rebuildState(const RefListWithHead<TrialWF>& wavefunction_batch,
                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                     const std::vector<bool>& rebuild_state)
{
  ScopedWallTimer timer_scope_guard(wavefunction_batch.getHead().TRIAL_WF_timers_[REBUILD_TIMER]);
  forEachComponentBatch(wavefunction_batch, REBUILD_TIMER,
                        [&](PsiPart& part, const RefListWithHead<PsiPart>& component_ref_list) {
                          part.batch_rebuildState(component_ref_list, particle_sets, rebuild_state);
                        });
}

void TrialWF::discardMove(int iat)
{
  for (int i = 0; i < Z.size(); i++)
    Z[i]->revertMove(iat);
  PhaseChange = 0;
}

void TrialWF::commitMove(ParticleSystem& P, int iat, bool allow_delayed_update)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[COMMIT_TIMER]);
  #pragma omp taskloop default(shared) if (tasking_enabled_)
  for (int i = 0; i < Z.size(); i++)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[COMMIT_TIMER + TIMER_STRIDE * i]);
    Z[i]->commitMove(P, iat, allow_delayed_update);
  }
  PhaseAngle += PhaseChange;
  PhaseChange = 0.0;
  log_magnitude_ = 0;
  for (int i = 0; i < Z.size(); i++)
    log_magnitude_ += std::real(Z[i]->get_cached_log());
}

void TrialWF::batch_commitOrRevertMove(const RefListWithHead<TrialWF>& wavefunction_batch,
                                             const RefListWithHead<ParticleSystem>& particle_sets,
                                             int iat,
                                             const std::vector<bool>& accepted_flags,
                                             bool allow_delayed_update)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[COMMIT_TIMER]);
  const int wf_component_total             = wf_head.Z.size();
  auto& trial_components = wf_head.Z;

  #pragma omp taskloop default(shared) if (wf_head.tasking_enabled_)
  for (int i = 0; i < wf_component_total; i++)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[COMMIT_TIMER + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    trial_components[i]->batch_commitOrRevertMove(component_ref_list, particle_sets, iat, accepted_flags, allow_delayed_update);
  }

  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    if (accepted_flags[iw])
    {
      TrialWF& wf       = wavefunction_batch[iw];
      wf.log_magnitude_ = 0;
      wf.PhaseAngle     = 0;
      wf.accumulateComponentLogs();
    }
}

void TrialWF::finishUpdates()
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[COMMIT_TIMER]);
  for (int i = 0; i < Z.size(); i++)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[COMMIT_TIMER + TIMER_STRIDE * i]);
    Z[i]->finishUpdates();
  }
}

void TrialWF::batch_finishUpdates(const RefListWithHead<TrialWF>& wavefunction_batch)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[COMMIT_TIMER]);
  forEachComponentBatch(wavefunction_batch, COMMIT_TIMER,
                        [](PsiPart& part, const RefListWithHead<PsiPart>& component_ref_list) {
                          part.batch_finishUpdates(component_ref_list);
                        });
}

TrialWF::WorkFloatType TrialWF::computeLogValue(ParticleSystem& P)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[REBUILD_TIMER]);
  P.G = 0.0;
  P.L = 0.0;
  LogPsiValue log_amplitude(0.0);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
#ifndef NDEBUG
    auto term_value = Z[i]->computeLogValue(P, P.G, P.L);
    log_amplitude += term_value;
#else
    log_amplitude += Z[i]->computeLogValue(P, P.G, P.L);
#endif
  }

  G = P.G;
  L = P.L;

  log_magnitude_  = std::real(log_amplitude);
  PhaseAngle = std::imag(log_amplitude);
  return log_magnitude_;
}

void TrialWF::batch_computeLogValue(const RefListWithHead<TrialWF>& wavefunction_batch,
                                       const RefListWithHead<ParticleSystem>& particle_sets)
{
  auto& wf_head = wavefunction_batch.getHead();
  auto& p_head  = particle_sets.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[REBUILD_TIMER]);

  constexpr WorkFloatType cnil(0);
  const auto gradient_ref_list(gatherGradientRefs(wavefunction_batch));
  const auto laplacian_ref_list(gatherLaplacianRefs(wavefunction_batch));

  const int particle_population = p_head.particleCount();
  auto resetDerivatives          = [particle_population, cnil](TrialWF& twf, ParticleSystem::ParticleDerivVec& per_ion_gradient,
                                          ParticleSystem::ParticleSecondDeriv& laplacian_values) {
    per_ion_gradient.resize(particle_population);
    laplacian_values.resize(particle_population);
    per_ion_gradient           = cnil;
    laplacian_values           = cnil;
    twf.log_magnitude_  = cnil;
    twf.PhaseAngle = cnil;
  };
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    resetDerivatives(wavefunction_batch[iw], gradient_ref_list[iw], laplacian_ref_list[iw]);

  auto& trial_components = wf_head.Z;
  const int wf_component_total             = wf_head.Z.size();
  for (int i = 0; i < wf_component_total; ++i)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    trial_components[i]->batch_computeLogValue(component_ref_list, particle_sets, gradient_ref_list, laplacian_ref_list);
  }

  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    ParticleSystem& particle_set      = particle_sets[iw];
    TrialWF& twf = wavefunction_batch[iw];
    twf.accumulateComponentLogs();
    particle_set.G = twf.G;
    particle_set.L = twf.L;
  }
}

void TrialWF::batch_computeLogPsiAllParticles(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                   const RefListWithHead<ParticleSystem>& particle_sets,
                                                   const std::vector<bool>& active_particle_mask)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[REBUILD_TIMER]);
  constexpr WorkFloatType cnil(0);
  const auto gradient_ref_list(gatherGradientRefs(wavefunction_batch));
  const auto laplacian_ref_list(gatherLaplacianRefs(wavefunction_batch));

  for (int iw = 0; iw < wavefunction_batch.size(); ++iw)
    if (active_particle_mask[iw])
    {
      const int particle_population = particle_sets[iw].particleCount();
      gradient_ref_list[iw].get().resize(particle_population);
      laplacian_ref_list[iw].get().resize(particle_population);
      gradient_ref_list[iw].get()       = cnil;
      laplacian_ref_list[iw].get()       = cnil;
      wavefunction_batch[iw].log_magnitude_  = cnil;
      wavefunction_batch[iw].PhaseAngle = cnil;
    }

  auto& trial_components = wf_head.Z;
  const int wf_component_total             = trial_components.size();
  for (int i = 0; i < wf_component_total; ++i)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    trial_components[i]->batch_computeLogPsiAllParticles(component_ref_list, particle_sets, gradient_ref_list, laplacian_ref_list, active_particle_mask);
  }

  for (int iw = 0; iw < wavefunction_batch.size(); ++iw)
    if (active_particle_mask[iw])
    {
      ParticleSystem& particle_set      = particle_sets[iw];
      TrialWF& twf = wavefunction_batch[iw];
      twf.accumulateComponentLogs();
      particle_set.G = twf.G;
      particle_set.L = twf.L;
    }
}

TrialWF::WorkFloatType TrialWF::computeLogChange(ParticleSystem& P, bool rebuild_everything)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[REBUILD_TIMER]);
  P.G = 0.0;
  P.L = 0.0;
  LogPsiValue log_amplitude(0.0);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    if (Z[i]->hasOptimizableOrbitals())
      log_amplitude += Z[i]->computeLogValue(P, P.G, P.L);
  }
  log_magnitude_  = std::real(log_amplitude);
  PhaseAngle = std::imag(log_amplitude);

  if (rebuild_everything)
  {
    ParticleSystem::ParticleDerivVec scratchGradient(P.G);
    ParticleSystem::ParticleSecondDeriv scratchLaplacian(P.L);

    for (int i = 0; i < Z.size(); ++i)
    {
      if (!Z[i]->hasOptimizableOrbitals())
        Z[i]->computeLogValue(P, scratchGradient, scratchLaplacian);
    }
  }
  return log_magnitude_;
}

void TrialWF::computeLogChangeSetup(ParticleSystem& P,
                                              WorkFloatType& logpsi_frozen_real,
                                              WorkFloatType& logpsi_optimizable_real,
                                              ParticleSystem::ParticleDerivVec& frozenGradient,
                                              ParticleSystem::ParticleSecondDeriv& frozenLaplacian)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[REBUILD_TIMER]);
  P.G    = 0.0;
  P.L    = 0.0;
  frozenLaplacian = 0.0;
  frozenGradient = 0.0;
  LogPsiValue logpsi_frozen(0.0);
  LogPsiValue logpsi_optimizable(0.0);

  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    if (Z[i]->hasOptimizableOrbitals())
      logpsi_optimizable += Z[i]->computeLogValue(P, P.G, P.L);
    else
      logpsi_frozen += Z[i]->computeLogValue(P, frozenGradient, frozenLaplacian);
  }
  P.G += frozenGradient;
  P.L += frozenLaplacian;
  coerceToReal(logpsi_frozen, logpsi_frozen_real);
  coerceToReal(logpsi_optimizable, logpsi_optimizable_real);
}

void TrialWF::batch_computeLogChangeSetup(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 std::vector<WorkFloatType>& logpsi_frozen_list,
                                                 std::vector<WorkFloatType>& logpsi_optimizable_list,
                                                 RefList<ParticleSystem::ParticleDerivVec>& frozen_gradient_list,
                                                 RefList<ParticleSystem::ParticleSecondDeriv>& frozen_laplacian_list)
{
  auto& wf_head = wavefunction_batch.getHead();
  auto& p_head  = particle_sets.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[REBUILD_TIMER]);
  constexpr WorkFloatType cnil(0);
  const int particle_population = p_head.particleCount();
  const auto gradient_ref_list(gatherGradientRefs(wavefunction_batch));
  const auto laplacian_ref_list(gatherLaplacianRefs(wavefunction_batch));

  auto resetDerivatives = [particle_population, cnil](TrialWF& twf, ParticleSystem::ParticleDerivVec& per_ion_gradient,
                                          ParticleSystem::ParticleSecondDeriv& laplacian_values) {
    per_ion_gradient.resize(particle_population);
    laplacian_values.resize(particle_population);
    per_ion_gradient           = cnil;
    laplacian_values           = cnil;
    twf.log_magnitude_  = cnil;
    twf.PhaseAngle = cnil;
  };
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    resetDerivatives(wavefunction_batch[iw], gradient_ref_list[iw], laplacian_ref_list[iw]);
  auto& trial_components = wf_head.Z;
  const int wf_component_total             = wf_head.Z.size();
  for (int i = 0; i < wf_component_total; ++i)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    if (trial_components[i]->hasOptimizableOrbitals())
    {
      trial_components[i]->batch_computeLogValue(component_ref_list, particle_sets, gradient_ref_list, laplacian_ref_list);
      for (int iw = 0; iw < wavefunction_batch.size(); iw++)
        logpsi_optimizable_list[iw] += std::real(component_ref_list[iw].get_cached_log());
    }
    else
    {
      trial_components[i]->batch_computeLogValue(component_ref_list, particle_sets, frozen_gradient_list, frozen_laplacian_list);
      for (int iw = 0; iw < wavefunction_batch.size(); iw++)
        logpsi_frozen_list[iw] += std::real(component_ref_list[iw].get_cached_log());
    }
  }

  auto sumIntoParticleSet = [](ParticleSystem& particle_set, TrialWF& twf, ParticleSystem::ParticleDerivVec& per_ion_gradient,
                          ParticleSystem::ParticleSecondDeriv& laplacian_values) {
    particle_set.G = twf.G + per_ion_gradient;
    particle_set.L = twf.L + laplacian_values;
  };
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    sumIntoParticleSet(particle_sets[iw], wavefunction_batch[iw], frozen_gradient_list[iw], frozen_laplacian_list[iw]);
}

void TrialWF::batch_computeLogChange(const RefListWithHead<TrialWF>& wavefunction_batch,
                                            const RefListWithHead<ParticleSystem>& particle_sets,
                                            std::vector<WorkFloatType>& logpsi_per_walker,
                                            RefList<ParticleSystem::ParticleDerivVec>& scratch_grad_refs,
                                            RefList<ParticleSystem::ParticleSecondDeriv>& scratch_laplacian_refs,
                                            bool rebuild_state)
{
  auto& p_head  = particle_sets.getHead();
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[REBUILD_TIMER]);
  constexpr WorkFloatType cnil(0);
  int particle_population = p_head.particleCount();
  const auto gradient_ref_list(gatherGradientRefs(wavefunction_batch));
  const auto laplacian_ref_list(gatherLaplacianRefs(wavefunction_batch));

  auto resetDerivatives = [particle_population, cnil](TrialWF& twf, ParticleSystem::ParticleDerivVec& per_ion_gradient,
                                          ParticleSystem::ParticleSecondDeriv& laplacian_values) {
    per_ion_gradient.resize(particle_population);
    laplacian_values.resize(particle_population);
    per_ion_gradient           = cnil;
    laplacian_values           = cnil;
    twf.log_magnitude_  = cnil;
    twf.PhaseAngle = cnil;
  };
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    resetDerivatives(wavefunction_batch[iw], gradient_ref_list[iw], laplacian_ref_list[iw]);

  auto& trial_components = wf_head.Z;
  const int wf_component_total             = wf_head.Z.size();

  for (int i = 0; i < wf_component_total; ++i)
    if (trial_components[i]->hasOptimizableOrbitals())
    {
      ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
      const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
      trial_components[i]->batch_computeLogValue(component_ref_list, particle_sets, gradient_ref_list, laplacian_ref_list);
      for (int iw = 0; iw < wavefunction_batch.size(); iw++)
        logpsi_per_walker[iw] += std::real(component_ref_list[iw].get_cached_log());
    }

  auto transferToParticleSet = [](ParticleSystem& particle_set, TrialWF& twf) {
    particle_set.G = twf.G;
    particle_set.L = twf.L;
  };
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    transferToParticleSet(particle_sets[iw], wavefunction_batch[iw]);

  if (rebuild_state)
    for (int i = 0; i < wf_component_total; ++i)
      if (!trial_components[i]->hasOptimizableOrbitals())
      {
        ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[REBUILD_TIMER + TIMER_STRIDE * i]);
        const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
        trial_components[i]->batch_computeLogValue(component_ref_list, particle_sets, scratch_grad_refs, scratch_laplacian_refs);
      }
}

TrialWF::ValueType TrialWF::computeRatio(ParticleSystem& P, int iat, ComponentFilter ct)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[VALUE_TIMER]);
  WaveAmplitude r(1.0);
  for (int i = 0; i < Z.size(); i++)
    if (selectedByFilter(*Z[i], ct))
    {
      ScopedWallTimer component_timer(COMPONENT_timers_[VALUE_TIMER + TIMER_STRIDE * i]);
      r *= Z[i]->ratio(P, iat);
    }

  NanDetector::screenParticleRatio(r, "TWF::computeRatio at particle " + std::to_string(iat));
  return static_cast<ValueType>(r);
}

void TrialWF::batch_calcRatio(const RefListWithHead<TrialWF>& wavefunction_batch,
                                     const RefListWithHead<ParticleSystem>& particle_sets,
                                     int iat,
                                     std::vector<WaveAmplitude>& ratio_values,
                                     ComponentFilter ct)
{
  const int num_trial_wfs = wavefunction_batch.size();
  ratio_values.resize(num_trial_wfs);
  std::fill(ratio_values.begin(), ratio_values.end(), WaveAmplitude(1));

  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[VALUE_TIMER]);
  const int wf_component_total             = wf_head.Z.size();
  auto& trial_components = wf_head.Z;

  std::vector<WaveAmplitude> component_walker_ratios(num_trial_wfs);
  for (int i = 0; i < wf_component_total; i++)
  {
    if (selectedByFilter(*trial_components[i], ct))
    {
      ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[VALUE_TIMER + TIMER_STRIDE * i]);
      const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
      trial_components[i]->batch_calcRatio(component_ref_list, particle_sets, iat, component_walker_ratios);
      std::transform(ratio_values.begin(), ratio_values.end(), component_walker_ratios.begin(), ratio_values.begin(),
                     std::multiplies<>());
    }
  }

  const std::string screen_label = "TWF::batch_calcRatio at particle " + std::to_string(iat);
  for (const WaveAmplitude& walker_ratio : ratio_values)
    NanDetector::screenParticleRatio(walker_ratio, screen_label);
  for (int iw = 0; iw < num_trial_wfs; iw++)
    wavefunction_batch[iw].PhaseChange = std::arg(ratio_values[iw]);
}

TrialWF::SpatialDeriv TrialWF::computeGradient(ParticleSystem& P, int iat)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[VDL_TIMER]);
  SpatialDeriv single_move_gradient;
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
    single_move_gradient += Z[i]->computeGradient(P, iat);
  }
  NanDetector::screenParticleGradients(single_move_gradient, "TWF::computeGradient at particle " + std::to_string(iat));
  return single_move_gradient;
}

TrialWF::SpatialDeriv TrialWF::computeGradientWithSpin(ParticleSystem& P, int iat, ComplexNum& spin_derivative)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[VDL_TIMER]);
  SpatialDeriv single_move_gradient;
  spin_derivative = 0;
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
    single_move_gradient += Z[i]->computeGradientWithSpin(P, iat, spin_derivative);
  }
  NanDetector::screenParticleGradients(single_move_gradient, "TWF::computeGradientWithSpin at particle " + std::to_string(iat));
  return single_move_gradient;
}

template<OffsetKind CT>
void TrialWF::batch_computeGradient(const RefListWithHead<TrialWF>& wavefunction_batch,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    int iat,
                                    TrialWFGradients<CT>& particle_gradient)
{
  const int num_trial_wfs = wavefunction_batch.size();
  particle_gradient            = TrialWFGradients<CT>(num_trial_wfs);

  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[VDL_TIMER]);

  TrialWFGradients<CT> accumulated_gradients(num_trial_wfs);
  forEachComponentBatch(wavefunction_batch, VDL_TIMER,
                        [&](PsiPart& part, const RefListWithHead<PsiPart>& component_ref_list) {
                          part.batch_computeGradient(component_ref_list, particle_sets, iat, accumulated_gradients);
                          particle_gradient += accumulated_gradients;
                        });

  const std::string screen_label = "TWF::batch_computeGradient at particle " + std::to_string(iat);
  std::for_each(particle_gradient.position_gradient_list.begin(), particle_gradient.position_gradient_list.end(),
                [&screen_label](const SpatialDeriv& walker_gradient) {
                  NanDetector::screenParticleGradients(walker_gradient, screen_label);
                });
}

TrialWF::ValueType TrialWF::computeRatioGrad(ParticleSystem& P, int iat, SpatialDeriv& single_move_gradient)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[VDL_TIMER]);
  single_move_gradient = 0.0;
  WaveAmplitude r(1.0);
  if (tasking_enabled_)
  {
    std::vector<SpatialDeriv> per_particle_gradients(Z.size(), SpatialDeriv(0.0));
    std::vector<WaveAmplitude> component_ratios(Z.size(), 0.0);
    #pragma omp taskloop default(shared)
    for (int i = 0; i < Z.size(); ++i)
    {
      ScopedWallTimer component_timer(COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
      component_ratios[i] = Z[i]->ratioAndGrad(P, iat, per_particle_gradients[i]);
    }

    for (int i = 0; i < Z.size(); ++i)
    {
      single_move_gradient += per_particle_gradients[i];
      r *= component_ratios[i];
    }
  }
  else
    for (int i = 0; i < Z.size(); ++i)
    {
      ScopedWallTimer component_timer(COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
      r *= Z[i]->ratioAndGrad(P, iat, single_move_gradient);
    }

  NanDetector::screenParticleRatio(r, "TWF::computeRatioGrad at particle " + std::to_string(iat));
  if (r != WaveAmplitude(0))
    NanDetector::screenParticleGradients(single_move_gradient, "TWF::computeRatioGrad at particle " + std::to_string(iat));
  LogPsiValue log_of_ratio = valueToLogPsi(r);
  PhaseChange         = std::imag(log_of_ratio);
  return static_cast<ValueType>(r);
}

TrialWF::ValueType TrialWF::computeRatioGradWithSpin(ParticleSystem& P,
                                                                      int iat,
                                                                      SpatialDeriv& single_move_gradient,
                                                                      ComplexNum& spin_derivative_iat)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[VDL_TIMER]);
  single_move_gradient     = 0.0;
  spin_derivative_iat = 0.0;
  WaveAmplitude r(1.0);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
    r *= Z[i]->ratioAndGradWithSpin(P, iat, single_move_gradient, spin_derivative_iat);
  }

  NanDetector::screenParticleRatio(r, "TWF::computeRatioGradWithSpin at particle " + std::to_string(iat));
  if (r != WaveAmplitude(0))
    NanDetector::screenParticleGradients(single_move_gradient, "TWF::computeRatioGradWithSpin at particle " + std::to_string(iat));
  LogPsiValue log_of_ratio = valueToLogPsi(r);
  PhaseChange         = std::imag(log_of_ratio);
  return static_cast<ValueType>(r);
}

template<OffsetKind CT>
void TrialWF::batch_computeRatioGrad(const RefListWithHead<TrialWF>& wavefunction_batch,
                                         const RefListWithHead<ParticleSystem>& particle_sets,
                                         int iat,
                                         std::vector<WaveAmplitude>& ratio_values,
                                         TrialWFGradients<CT>& proposed_gradients)
{
  const int num_trial_wfs = wavefunction_batch.size();
  ratio_values.resize(num_trial_wfs);
  std::fill(ratio_values.begin(), ratio_values.end(), WaveAmplitude(1));
  proposed_gradients = TrialWFGradients<CT>(num_trial_wfs);

  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[VDL_TIMER]);
  const int wf_component_total             = wf_head.Z.size();
  auto& trial_components = wf_head.Z;

  if (wf_head.tasking_enabled_)
  {
    std::vector<std::vector<WaveAmplitude>> component_ratio_sets(wf_component_total, std::vector<WaveAmplitude>(wavefunction_batch.size()));
    std::vector<TrialWFGradients<CT>> component_gradient_sets(wf_component_total, TrialWFGradients<CT>(num_trial_wfs));
    #pragma omp taskloop default(shared)
    for (int i = 0; i < wf_component_total; ++i)
    {
      ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
      const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
      trial_components[i]->batch_ratioAndGrad(component_ref_list, particle_sets, iat, component_ratio_sets[i], component_gradient_sets[i]);
    }

    for (const auto& part_gradients : component_gradient_sets)
      proposed_gradients += part_gradients;
    for (int iw = 0; iw < num_trial_wfs; iw++)
      for (int i = 0; i < wf_component_total; ++i)
        ratio_values[iw] *= component_ratio_sets[i][iw];
  }
  else
  {
    std::vector<WaveAmplitude> component_walker_ratios(wavefunction_batch.size());
    for (int i = 0; i < wf_component_total; ++i)
    {
      ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[VDL_TIMER + TIMER_STRIDE * i]);
      const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
      trial_components[i]->batch_ratioAndGrad(component_ref_list, particle_sets, iat, component_walker_ratios, proposed_gradients);
      std::transform(ratio_values.begin(), ratio_values.end(), component_walker_ratios.begin(), ratio_values.begin(),
                     std::multiplies<>());
    }
  }

  const std::string screen_label = "TWF::batch_computeRatioGrad at particle " + std::to_string(iat);
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    wavefunction_batch[iw].PhaseChange = std::arg(ratio_values[iw]);
    NanDetector::screenParticleRatio(ratio_values[iw], screen_label);
    if (ratio_values[iw] != WaveAmplitude(0))
      NanDetector::screenParticleGradients(proposed_gradients.position_gradient_list[iw], screen_label);
  }
}

TrialWF::LogPsiValue TrialWF::computeLogGradLap(ParticleSystem& P, bool fullrecompute)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[WALKER_IO_TIMER]);
  P.G = 0.0;
  P.L = 0.0;
  LogPsiValue log_amplitude(0.0);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[WALKER_IO_TIMER + TIMER_STRIDE * i]);
    log_amplitude += Z[i]->computeLogGradLap(P, P.G, P.L, fullrecompute);
  }

  G          = P.G;
  L          = P.L;
  log_magnitude_  = std::real(log_amplitude);
  PhaseAngle = std::imag(log_amplitude);
  return log_amplitude;
}

void TrialWF::batch_computeLogGradLap(const RefListWithHead<TrialWF>& wavefunction_batch,
                                      const RefListWithHead<ParticleSystem>& particle_sets,
                                      bool fullrecompute)
{
  auto& p_head  = particle_sets.getHead();
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[WALKER_IO_TIMER]);

  constexpr WorkFloatType cnil(0);
  const auto gradient_ref_list(gatherGradientRefs(wavefunction_batch));
  const auto laplacian_ref_list(gatherLaplacianRefs(wavefunction_batch));

  const int particle_population = p_head.particleCount();
  for (TrialWF& wfs : wavefunction_batch)
  {
    wfs.G.resize(particle_population);
    wfs.L.resize(particle_population);
    wfs.G          = cnil;
    wfs.L          = cnil;
  }

  forEachComponentBatch(wavefunction_batch, WALKER_IO_TIMER,
                        [&](PsiPart& part, const RefListWithHead<PsiPart>& component_ref_list) {
                          part.batch_computeLogGradLap(component_ref_list, particle_sets, gradient_ref_list,
                                                       laplacian_ref_list, fullrecompute);
                        });

  for (TrialWF& twf : wavefunction_batch)
  {
    twf.log_magnitude_ = cnil;
    twf.PhaseAngle     = cnil;
    twf.accumulateComponentLogs();
  }

  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    particle_sets[iw].G = wavefunction_batch[iw].G;
    particle_sets[iw].L = wavefunction_batch[iw].L;
  }
}

void TrialWF::computeRatios(const ProbeParticleSet& VP, std::vector<ValueType>& ratio_values, ComponentFilter ct)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[NONLOCAL_RATIO_TIMER]);
  assert(VP.particleCount() == ratio_values.size());
  std::vector<ValueType> t(ratio_values.size());
  std::fill(ratio_values.begin(), ratio_values.end(), 1.0);
  for (int i = 0; i < Z.size(); ++i)
    if (selectedByFilter(*Z[i], ct))
    {
      ScopedWallTimer component_timer(COMPONENT_timers_[NONLOCAL_RATIO_TIMER + TIMER_STRIDE * i]);
      Z[i]->computeRatios(VP, t);
      for (int j = 0; j < ratio_values.size(); ++j)
        ratio_values[j] *= t[j];
    }
}

void TrialWF::computeSpinorRatios(const ProbeParticleSet& VP,
                                             const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                             std::vector<ValueType>& ratio_values) const
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[NONLOCAL_RATIO_TIMER]);
  assert(VP.particleCount() == ratio_values.size());
  std::vector<ValueType> t(ratio_values.size());
  std::fill(ratio_values.begin(), ratio_values.end(), 1.0);
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[NONLOCAL_RATIO_TIMER + TIMER_STRIDE * i]);
    Z[i]->computeSpinorRatios(VP, spin_mult_pair, t);
    for (int j = 0; j < ratio_values.size(); ++j)
      ratio_values[j] *= t[j];
  }
}

void TrialWF::batch_computeRatios(const RefListWithHead<TrialWF>& wavefunction_batch,
                                          const RefListWithHead<const ProbeParticleSet>& vp_group,
                                          const RefList<std::vector<ValueType>>& ratio_vec_list,
                                          ComponentFilter ct)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[NONLOCAL_RATIO_TIMER]);
  auto& trial_components = wf_head.Z;
  std::vector<std::vector<ValueType>> t(ratio_vec_list.size());
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    std::vector<ValueType>& ratio_values = ratio_vec_list[iw];
    assert(vp_group[iw].particleCount() == ratio_values.size());
    std::fill(ratio_values.begin(), ratio_values.end(), 1.0);
    t[iw].resize(ratio_values.size());
  }

  for (int i = 0; i < trial_components.size(); i++)
    if (selectedByFilter(*trial_components[i], ct))
    {
      ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[NONLOCAL_RATIO_TIMER + TIMER_STRIDE * i]);
      const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
      trial_components[i]->batch_computeRatios(component_ref_list, vp_group, t);
      for (int iw = 0; iw < wavefunction_batch.size(); iw++)
      {
        std::vector<ValueType>& ratio_values = ratio_vec_list[iw];
        for (int j = 0; j < ratio_values.size(); ++j)
          ratio_values[j] *= t[iw][j];
      }
    }
}

void TrialWF::batch_computeSpinorRatios(
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<const ProbeParticleSet>& vp_group,
    const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
    const RefList<std::vector<ValueType>>& ratio_vec_list)
{
  auto& wf_head = wavefunction_batch.getHead();
  ScopedWallTimer timer_scope_guard(wf_head.TRIAL_WF_timers_[NONLOCAL_RATIO_TIMER]);
  auto& trial_components = wf_head.Z;
  std::vector<std::vector<ValueType>> t(ratio_vec_list.size());
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    std::vector<ValueType>& ratio_values = ratio_vec_list[iw];
    assert(vp_group[iw].particleCount() == ratio_values.size());
    std::fill(ratio_values.begin(), ratio_values.end(), 1.0);
    t[iw].resize(ratio_values.size());
  }

  for (int i = 0; i < trial_components.size(); i++)
  {
    ScopedWallTimer component_timer(wf_head.COMPONENT_timers_[NONLOCAL_RATIO_TIMER + TIMER_STRIDE * i]);
    const auto component_ref_list(gatherComponentRefs(wavefunction_batch, i));
    trial_components[i]->batch_computeSpinorRatios(component_ref_list, vp_group, spin_factor_pair_list, t);
    for (int iw = 0; iw < wavefunction_batch.size(); iw++)
    {
      std::vector<ValueType>& ratio_values = ratio_vec_list[iw];
      for (int j = 0; j < ratio_values.size(); ++j)
        ratio_values[j] *= t[iw][j];
    }
  }
}

void TrialWF::computeRatiosAllToOne(ParticleSystem& P, std::vector<ValueType>& ratio_values)
{
  ScopedWallTimer timer_scope_guard(TRIAL_WF_timers_[VALUE_TIMER]);
  std::fill(ratio_values.begin(), ratio_values.end(), 1.0);
  std::vector<ValueType> t(ratio_values.size());
  for (int i = 0; i < Z.size(); ++i)
  {
    ScopedWallTimer timer_scope_guard(COMPONENT_timers_[VALUE_TIMER + TIMER_STRIDE * i]);
    Z[i]->computeRatiosAllToOne(P, t);
    for (int j = 0; j < t.size(); ++j)
      ratio_values[j] *= t[j];
  }
}

void TrialWF::computeHessian(ParticleSystem& P, SecondDerivVector& hessians_out)
{
  hessians_out.resize(P.particleCount());

  for (int i = 0; i < Z.size(); i++)
  {
    SecondDerivVector hessian_increment(hessians_out);
    hessian_increment = 0.0;
    Z[i]->computeHessian(P, hessian_increment);
    hessians_out += hessian_increment;
  }
}

TrialWF::SpatialDeriv TrialWF::computeSourceGradient(ParticleSystem& P, ParticleSystem& emitter, int iat)
{
  SpatialDeriv single_move_gradient = SpatialDeriv();
  for (int i = 0; i < Z.size(); ++i)
    single_move_gradient += Z[i]->computeSourceGradient(P, emitter, iat);
  return single_move_gradient;
}

TrialWF::SpatialDeriv TrialWF::computeSourceGradient(
    ParticleSystem& P,
    ParticleSystem& emitter,
    int iat,
    FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
    FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim)
{
  SpatialDeriv single_move_gradient = SpatialDeriv();
  for (int dim = 0; dim < CORE_DIM; dim++)
    for (int i = 0; i < second_grads[0].size(); i++)
    {
      second_grads[dim][i] = SpatialDeriv();
      lapl_per_dim[dim][i] = 0.0;
    }
  for (int i = 0; i < Z.size(); ++i)
    single_move_gradient += Z[i]->computeSourceGradient(P, emitter, iat, second_grads, lapl_per_dim);
  return single_move_gradient;
}

void TrialWF::computeWeightedDerivRatios(const ProbeParticleSet& VP,
                                                    const TunableParamSet& optimizable_params,
                                                    const std::vector<ValueType>& weight_values,
                                                    std::vector<ValueType>& ratio_values,
                                                    Vector<ValueType>& param_deriv_local_op)
{
  const size_t nq = ratio_values.size();
  assert(weight_values.size() == nq);

  const size_t strain_count = Z.size();
  std::vector<std::vector<ValueType>> coeff_ratio_vals(strain_count, std::vector<ValueType>(nq));
  std::fill(ratio_values.begin(), ratio_values.end(), ValueType(1));

  for (size_t i = 0; i < strain_count; ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[NONLOCAL_RATIO_TIMER + TIMER_STRIDE * i]);
    Z[i]->computeRatios(VP, coeff_ratio_vals[i]);
    for (size_t q = 0; q < nq; ++q)
      ratio_values[q] *= coeff_ratio_vals[i][q];
  }

  std::vector<ValueType> other_weights(nq);
  for (size_t i = 0; i < strain_count; ++i)
  {
    if (!Z[i]->hasOptimizableOrbitals())
      continue;

    ScopedWallTimer component_timer(COMPONENT_timers_[PARAM_DERIVATIVE_TIMER + TIMER_STRIDE * i]);
    for (size_t q = 0; q < nq; ++q)
    {
      ValueType w = weight_values[q];
      for (size_t j = 0; j < strain_count; ++j)
        if (j != i)
          w *= coeff_ratio_vals[j][q];
      other_weights[q] = w;
    }
    Z[i]->computeWeightedDerivRatios(VP, optimizable_params, other_weights, coeff_ratio_vals[i], param_deriv_local_op);
  }
}

void TrialWF::computeWeightedSpinorDerivRatios(
    const ProbeParticleSet& VP,
    const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
    const TunableParamSet& optimizable_params,
    std::vector<ValueType>& ratio_values,
    Vector<ValueType>& param_deriv_local_op)
{
  const size_t nq    = ratio_values.size();
  const size_t strain_count = Z.size();
  std::vector<std::vector<ValueType>> coeff_ratio_vals(strain_count, std::vector<ValueType>(nq));
  std::fill(ratio_values.begin(), ratio_values.end(), ValueType(1));

  for (size_t i = 0; i < strain_count; ++i)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[NONLOCAL_RATIO_TIMER + TIMER_STRIDE * i]);
    Z[i]->computeSpinorRatios(VP, spin_mult_pair, coeff_ratio_vals[i]);
    for (size_t q = 0; q < nq; ++q)
      ratio_values[q] *= coeff_ratio_vals[i][q];
  }

  std::vector<ValueType> other_weights(nq);
  for (size_t i = 0; i < strain_count; ++i)
  {
    if (!Z[i]->hasOptimizableOrbitals())
      continue;

    ScopedWallTimer component_timer(COMPONENT_timers_[PARAM_DERIVATIVE_TIMER + TIMER_STRIDE * i]);
    for (size_t q = 0; q < nq; ++q)
    {
      ValueType w(1);
      for (size_t j = 0; j < strain_count; ++j)
        if (j != i)
          w *= coeff_ratio_vals[j][q];
      other_weights[q] = w;
    }
    Z[i]->computeWeightedSpinorDerivRatios(VP, spin_mult_pair, optimizable_params, other_weights, coeff_ratio_vals[i], param_deriv_local_op);
  }
}

void TrialWF::collectOptimizerDerivs(ParticleSystem& P,
                                            const TunableParamSet& optimizable_params,
                                            Vector<ValueType>& logpsi_param_derivs,
                                            Vector<ValueType>& param_deriv_local_op)
{
  for (int i = 0; i < Z.size(); i++)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[PARAM_DERIVATIVE_TIMER + TIMER_STRIDE * i]);
    Z[i]->collectOptimizerDerivs(P, optimizable_params, logpsi_param_derivs, param_deriv_local_op);
  }
}

void TrialWF::collectOptimizerDerivsWF(ParticleSystem& P, const TunableParamSet& optimizable_params, Vector<ValueType>& logpsi_param_derivs)
{
  for (int i = 0; i < Z.size(); i++)
  {
    ScopedWallTimer component_timer(COMPONENT_timers_[PARAM_DERIVATIVE_TIMER + TIMER_STRIDE * i]);
    Z[i]->collectOptimizerDerivsWF(P, optimizable_params, logpsi_param_derivs);
  }
}

TrialWF::WorkFloatType TrialWF::KineticEnergyCorrection() const
{
  WorkFloatType sum = 0.0;
  for (int i = 0; i < Z.size(); ++i)
    sum += Z[i]->KineticEnergyCorrection();
  return sum;
}

template void TrialWF::batch_computeGradient<OffsetKind::POS>(const RefListWithHead<TrialWF>& wavefunction_batch,
                                                              const RefListWithHead<ParticleSystem>& particle_sets,
                                                              int iat,
                                                              TrialWFGradients<OffsetKind::POS>& particle_gradient);
template void TrialWF::batch_computeGradient<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& particle_gradient);
template void TrialWF::batch_computeRatioGrad<OffsetKind::POS>(
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<WaveAmplitude>& ratio_values,
    TrialWFGradients<OffsetKind::POS>& particle_gradient);
template void TrialWF::batch_computeRatioGrad<OffsetKind::SPIN_AUGMENTED>(
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    int iat,
    std::vector<WaveAmplitude>& ratio_values,
    TrialWFGradients<OffsetKind::SPIN_AUGMENTED>& particle_gradient);

}
