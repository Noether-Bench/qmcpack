#include "PseudoCoreOperator.h"
#include <optional>
#include <stdexcept>
#include <Distances/SeparationTable.h>
#include <IterHelpers.h>
#include <WorkspacePool.h>
#include "PseudoCoreComponent.h"
#include "TmoveOperator.h"
#include "MCHamiltonians/IonPairJob.h"
#include "CPU/BLAS.hpp"
#include "MiscTools/StopWatch.h"

namespace simlib
{

struct PseudoCoreOperator::PseudoCoreBatchResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  { return std::make_unique<PseudoCoreBatchResource>(*this); }

  PseudoCoreBatchResource() : ReusableObject("PseudoCoreOperator") {}

  WorkspacePool resource_bundle{"NLPPcollection"};
  Table2D<WorkFloat> elec_samples;
  Table2D<WorkFloat> ion_samples;
};

PseudoCoreOperator::PseudoCoreOperator(ParticleSystem& ion_pset_ptr,
                                       ParticleSystem& els,
                                       bool enable_locality_approx,
                                       RatioScheme ratio_scheme)
    : ForceContribution(ion_pset_ptr, els),
      rngSource(nullptr),
      IonSetRef(ion_pset_ptr),
      det_localize(enable_locality_approx),
      vp_(ratio_scheme == RatioScheme::VirtualParticles ? std::make_unique<ProbeParticleSet>(els) : nullptr),
      ElecSet(els),
      ion_neighbors(els.particleCount(), ion_pset_ptr.particleCount(), PP)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(IonSetRef, els);
  distTableIndex  = els.attachDistTable(IonSetRef);
  auto ion_slots = IonSetRef.particleCount();
  PP.resize(ion_slots, nullptr);
  output_prefix_ = "FNL";
  RadialSet.resize(IonSetRef.speciesRegistry().particleCount());
  PulayCorrection.resize(ion_slots);
  move_scheme_.set(PSEUDOCORE, 1);
  pseudo_jobs.resize(els.species_total());
  for (size_t ig = 0; ig < els.species_total(); ig++)
  {
    pseudo_jobs[ig].reserve(2 * els.species_population(ig));
  }
}

PseudoCoreOperator::PseudoCoreOperator(const PseudoCoreOperator& pseudo_comp, ParticleSystem& els)
    : ForceContribution(pseudo_comp.IonSetRef, els),
      rngSource(nullptr),
      IonSetRef(pseudo_comp.IonSetRef),
      det_localize(pseudo_comp.det_localize),
      vp_(pseudo_comp.vp_ ? std::make_unique<ProbeParticleSet>(els, pseudo_comp.vp_->countDistTables()) : nullptr),
      ElecSet(els),
      ion_neighbors(pseudo_comp.ion_neighbors)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(IonSetRef, els);
  distTableIndex  = els.attachDistTable(IonSetRef);
  auto ion_slots = IonSetRef.particleCount();
  PP.resize(ion_slots, nullptr);
  output_prefix_ = "FNL";
  RadialSet.resize(IonSetRef.speciesRegistry().particleCount());
  PulayCorrection.resize(ion_slots);
  move_scheme_.set(PSEUDOCORE, 1);
  pseudo_jobs.resize(els.species_total());
  for (size_t ig = 0; ig < els.species_total(); ig++)
  {
    pseudo_jobs[ig].reserve(2 * els.species_population(ig));
  }
  for (int ig = 0; ig < pseudo_comp.RadialSet.size(); ++ig)
    if (pseudo_comp.RadialSet[ig])
      attachGroupComponent(ig, std::make_unique<PseudoCoreComponent>(*pseudo_comp.RadialSet[ig], els));
}

PseudoCoreOperator::~PseudoCoreOperator() = default;


void PseudoCoreOperator::buildOneBodyOpMatrix(ParticleSystem& P,
                                                  const TrialWFDerivEvaluator& psi,
                                                  std::vector<OrbitalValueTable>& B)
{
  bool retainGrid = true;
  for (int ipp = 0; ipp < RadialSet.size(); ipp++)
    if (RadialSet[ipp])
      if (!retainGrid)
        RadialSet[ipp]->rotateKnotGrid(drawOrientationTensor(*rngSource));

  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int ig = 0; ig < P.species_total(); ++ig)
  {
    for (int jel = P.first(ig); jel < P.last(ig); ++jel)
    {
      const auto& pair_separation  = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (int iat = 0; iat < PP.size(); iat++)
        if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
          PP[iat]->accumulateOpMatrixTerm(P, iat, psi, jel, pair_separation[iat], -pair_displacements[iat], B);
    }
  }
}

void PseudoCoreOperator::buildOneBodyForceDerivMatrix(ParticleSystem& P,
                                                            ParticleSystem& emitter,
                                                            const TrialWFDerivEvaluator& psi,
                                                            const int source_index,
                                                            std::vector<std::vector<OrbitalValueTable>>& force_op_matrices)
{
  bool retainGrid = true;
  for (int ipp = 0; ipp < RadialSet.size(); ipp++)
    if (RadialSet[ipp])
      if (!retainGrid)
        RadialSet[ipp]->rotateKnotGrid(drawOrientationTensor(*rngSource));

  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int ig = 0; ig < P.species_total(); ++ig)
  {
    for (int jel = P.first(ig); jel < P.last(ig); ++jel)
    {
      const auto& pair_separation  = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (int iat = 0; iat < PP.size(); iat++)
        if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
          PP[iat]->accumulateOpMatrixIonDerivTerm(P, emitter, iat, source_index, psi, jel, pair_separation[iat], -pair_displacements[iat],
                                                         force_op_matrices);
    }
  }
}

void PseudoCoreOperator::buildOneBodyStrainDerivMatrices(ParticleSystem& P,
                                                              const TrialWFDerivEvaluator& psi,
                                                              StrainDerivTables& strain_op_matrices)
{
  if (!vp_)
    throw std::runtime_error("PseudoCoreOperator::buildOneBodyStrainDerivMatrix requires a "
                             "ProbeParticleSet. Set algorithm=\"walker_driver\" on the pseudopotential pair potential "
                             "when using the strain estimator.");

  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int ig = 0; ig < P.species_total(); ++ig)
  {
    for (int jel = P.first(ig); jel < P.last(ig); ++jel)
    {
      const auto& pair_separation  = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (int iat = 0; iat < PP.size(); iat++)
        if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
          PP[iat]->accumulateOpMatrixStrainTerms(P, *vp_, iat, psi, jel, pair_separation[iat], -pair_displacements[iat], strain_op_matrices);
    }
  }
}

void PseudoCoreOperator::buildOneBodyStrainDerivMatrix(ParticleSystem& P,
                                                             const TrialWFDerivEvaluator& psi,
                                                             const int mu,
                                                             const int nu,
                                                             std::vector<OrbitalValueTable>& strain_op_matrices)
{
  StrainDerivTables strain_scratch;
  for (auto& comp : strain_scratch)
  {
    comp.resize(strain_op_matrices.size());
    for (size_t ig = 0; ig < strain_op_matrices.size(); ++ig)
    {
      comp[ig].resize(strain_op_matrices[ig].rows(), strain_op_matrices[ig].cols());
      comp[ig] = ValueType(0.0);
    }
  }
  buildOneBodyStrainDerivMatrices(P, psi, strain_scratch);
  const auto& component_view = strain_scratch[mu * CORE_DIM + nu];
  for (size_t ig = 0; ig < strain_op_matrices.size(); ++ig)
    for (int i = 0; i < strain_op_matrices[ig].rows(); ++i)
      for (int j = 0; j < strain_op_matrices[ig].cols(); ++j)
        strain_op_matrices[ig](i, j) += component_view[ig](i, j);
}

PseudoCoreOperator::Result_t PseudoCoreOperator::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  evaluateKernel(psi, P, false);
  return stored_value_;
}

PseudoCoreOperator::Result_t PseudoCoreOperator::evaluateWithoutTmoves(TrialWF& psi, ParticleSystem& P)
{
  evaluateKernel(psi, P, false, true);
  return stored_value_;
}

void PseudoCoreOperator::batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                      const RefListWithHead<TrialWF>& wavefunction_batch,
                                      const RefListWithHead<ParticleSystem>& particle_sets) const
{ batch_evaluateKernel(operator_batch, wavefunction_batch, particle_sets, false, std::nullopt); }

PseudoCoreOperator::Result_t PseudoCoreOperator::evaluateWithTmoves(TrialWF& psi, ParticleSystem& P)
{
  evaluateKernel(psi, P, true);
  return stored_value_;
}

void PseudoCoreOperator::batch_evaluateWithTmoves(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                   const RefListWithHead<TrialWF>& wavefunction_batch,
                                                   const RefListWithHead<ParticleSystem>& particle_sets) const
{ batch_evaluateKernel(operator_batch, wavefunction_batch, particle_sets, true, std::nullopt); }

void PseudoCoreOperator::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                 const RefListWithHead<TrialWF>& wavefunction_batch,
                                                 const RefListWithHead<ParticleSystem>& particle_sets,
                                                 const std::vector<ValueHookVector<WorkFloat>>& observers,
                                                 const std::vector<ValueHookVector<WorkFloat>>& ion_observer_lists) const
{
  std::optional<ValueHookOption<WorkFloat>> listener_opts(std::in_place, observers, ion_observer_lists);
  batch_evaluateKernel(operator_batch, wavefunction_batch, particle_sets, false, listener_opts);
}

void PseudoCoreOperator::batch_evaluatePerParticleWithKinetic(
    const RefListWithHead<HamiltonianTerm>& operator_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const std::vector<ValueHookVector<WorkFloat>>& observers,
    const std::vector<ValueHookVector<WorkFloat>>& ion_observer_lists) const
{
  std::optional<ValueHookOption<WorkFloat>> listener_opts(std::in_place, observers, ion_observer_lists);
  batch_evaluateKernel(operator_batch, wavefunction_batch, particle_sets, true, listener_opts);
}

void PseudoCoreOperator::evaluateKernel(TrialWF& psi, ParticleSystem& P, bool collect_all_tmoves, bool retain_grid)
{
  if (collect_all_tmoves)
    tmove_all_.clear();

  stored_value_ = 0.0;

  if (!retain_grid)
    for (int ipp = 0; ipp < RadialSet.size(); ipp++)
      if (RadialSet[ipp])
        RadialSet[ipp]->rotateKnotGrid(drawOrientationTensor(*rngSource));

  ion_neighbors.clear();
  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int ig = 0; ig < P.species_total(); ++ig)
  {
    psi.setupGroup(P, ig);
    for (int jel = P.first(ig); jel < P.last(ig); ++jel)
    {
      const auto& pair_separation  = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (int iat = 0; iat < PP.size(); iat++)
        if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
        {
          WorkFloat pair_energy =
              PP[iat]->evaluatePairPotential(P, vp_ ? makeNullableRef<ProbeParticleSet>(*vp_) : std::nullopt, iat, psi, jel,
                                   pair_separation[iat], -pair_displacements[iat],
                                   collect_all_tmoves ? makeNullableRef<std::vector<TmoveRecord>>(tmove_all_)
                                                   : std::nullopt,
                                   det_localize);
          ion_neighbors.registerNeighborPair(jel, iat);

          stored_value_ += pair_energy;
        }
    }
  }

}

void PseudoCoreOperator::collectPairJobs(const ParticleSystem& P, bool collect_all_tmoves, bool retain_grid)
{
  if (collect_all_tmoves)
    tmove_all_.clear();

  if (!retain_grid)
    for (int ipp = 0; ipp < RadialSet.size(); ipp++)
      if (RadialSet[ipp])
        RadialSet[ipp]->rotateKnotGrid(drawOrientationTensor(*rngSource));

  ion_neighbors.clear();
  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int ig = 0; ig < P.species_total(); ++ig)
  {
    auto& nlpp_job_list = pseudo_jobs[ig];
    nlpp_job_list.clear();

    for (int jel = P.first(ig); jel < P.last(ig); ++jel)
    {
      const auto& pair_separation    = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (int iat = 0; iat < PP.size(); iat++)
        if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
        {
          ion_neighbors.registerNeighborPair(jel, iat);
          nlpp_job_list.emplace_back(iat, jel, pair_separation[iat], -pair_displacements[iat]);
        }
    }
  }

  stored_value_ = 0.0;
}

void PseudoCoreOperator::batch_evaluateKernel(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                          const RefListWithHead<TrialWF>& wavefunction_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          bool collect_all_tmoves,
                                          const std::optional<ValueHookOption<WorkFloat>> observers,
                                          bool retain_grid)
{
  auto& O_head           = operator_batch.getDowncastHead<PseudoCoreOperator>();
  ParticleSystem& pset_head = particle_sets.getHead();
  const size_t nw          = operator_batch.size();

  for (size_t iw = 0; iw < nw; iw++)
    operator_batch.getDowncastElement<PseudoCoreOperator>(iw).collectPairJobs(particle_sets[iw], collect_all_tmoves, retain_grid);

  PseudoCoreBatchResource* const sample_buffers = observers ? &O_head.batch_scratch_handle_.fetchResource() : nullptr;
  if (sample_buffers)
  {
    sample_buffers->elec_samples.resize(nw, pset_head.particleCount());
    sample_buffers->ion_samples.resize(nw, O_head.IonSetRef.particleCount());
  }

  auto pseudo_comp_iter = std::find_if(O_head.RadialSet.begin(), O_head.RadialSet.end(), [](auto& ptr) { return bool(ptr); });
  assert(pseudo_comp_iter != std::end(O_head.RadialSet));

  RefList<PseudoCoreOperator> pseudo_core_op_list;
  RefListWithHead<PseudoCoreComponent> nonlocal_term_list(**pseudo_comp_iter);
  RefListWithHead<ParticleSystem> particle_set_list(pset_head);
  RefListWithHead<TrialWF> trial_wf_list(wavefunction_batch.getHead());

  RefList<const IonPairJob<WorkFloat>> job_list;
  RefList<ProbeParticleSet> vp_group;
  std::vector<WorkFloat> pair_potentials(nw);
  RefList<std::vector<TmoveRecord>> tmove_xy_all_ref_list;

  pseudo_core_op_list.reserve(nw);
  nonlocal_term_list.reserve(nw);
  particle_set_list.reserve(nw);
  trial_wf_list.reserve(nw);
  job_list.reserve(nw);
  tmove_xy_all_ref_list.reserve(nw);
  std::vector<size_t> active_walker_list;
  active_walker_list.reserve(nw);

  for (int ig = 0; ig < pset_head.species_total(); ++ig)
  {
    TrialWF::batch_setupGroup(wavefunction_batch, particle_sets, ig);

    size_t max_job_count = 0;
    for (size_t iw = 0; iw < nw; iw++)
    {
      const auto& O = operator_batch.getDowncastElement<PseudoCoreOperator>(iw);
      max_job_count  = std::max(max_job_count, O.pseudo_jobs[ig].size());
    }

    for (size_t job_index = 0; job_index < max_job_count; job_index++)
    {
      pseudo_core_op_list.clear();
      nonlocal_term_list.clear();
      particle_set_list.clear();
      trial_wf_list.clear();
      job_list.clear();
      tmove_xy_all_ref_list.clear();
      active_walker_list.clear();
      vp_group.reserve(nw);
      for (size_t iw = 0; iw < nw; iw++)
      {
        auto& O = operator_batch.getDowncastElement<PseudoCoreOperator>(iw);
        if (job_index < O.pseudo_jobs[ig].size())
        {
          const auto& job = O.pseudo_jobs[ig][job_index];
          pseudo_core_op_list.push_back(O);
          active_walker_list.push_back(iw);
          nonlocal_term_list.push_back(*O.PP[job.ion_ordinal]);
          particle_set_list.push_back(particle_sets[iw]);
          if (O.vp_)
            vp_group.push_back(*O.vp_);
          trial_wf_list.push_back(wavefunction_batch[iw]);
          job_list.push_back(job);
          if (collect_all_tmoves)
            tmove_xy_all_ref_list.push_back(O.tmove_all_);
        }
      }

      O_head.evaluatePairBatch(nonlocal_term_list, particle_set_list, vp_group, trial_wf_list, job_list, tmove_xy_all_ref_list,
                               collect_all_tmoves, pair_potentials);

      for (size_t j = 0; j < pseudo_core_op_list.size(); j++)
      {
        PseudoCoreOperator& ecp = pseudo_core_op_list[j];
        ecp.stored_value_ += pair_potentials[j];

        if (sample_buffers)
        {
          const IonPairJob<WorkFloat>& job = job_list[j];
          const size_t iw                  = active_walker_list[j];
          sample_buffers->elec_samples(iw, job.electron_slot) += 0.5 * pair_potentials[j];
          sample_buffers->ion_samples(iw, job.ion_ordinal) += 0.5 * pair_potentials[j];
        }
      }
    }
  }

  if (sample_buffers)
  {
    auto& elec_samples    = sample_buffers->elec_samples;
    auto& ion_samples     = sample_buffers->ion_samples;
    int electron_quantity = pset_head.particleCount();
    const std::string ion_listener_label{O_head.displayName() + "Ion"};
    for (int iw = 0; iw < nw; ++iw)
    {
      Vector<WorkFloat> elec_sample(elec_samples.begin(iw), electron_quantity);
      Vector<WorkFloat> ion_sample(ion_samples.begin(iw), O_head.IonSetRef.particleCount());
      for (const ValueHookVector<WorkFloat>& probe : observers->electron_hooks)
        probe.print_report(iw, O_head.displayName(), elec_sample);

      for (const ValueHookVector<WorkFloat>& probe : observers->ion_hooks)
        probe.print_report(iw, ion_listener_label, ion_sample);
    }
    elec_samples = 0.0;
    ion_samples = 0.0;
  }
}

void PseudoCoreOperator::accumulateIonForceTerms(ParticleSystem& P,
                                            ParticleSystem& ion_pset_ptr,
                                            TrialWF& psi,
                                            ParticleSystem::ParticleCoordList& direct_terms,
                                            ParticleSystem::ParticleCoordList& basis_terms)
{
  stored_value_    = 0.0;
  ion_forces_   = 0;
  PulayCorrection = 0;

  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int ig = 0; ig < P.species_total(); ++ig)
  {
    psi.setupGroup(P, ig);
    for (int jel = P.first(ig); jel < P.last(ig); ++jel)
    {
      const auto& pair_separation  = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (int iat = 0; iat < PP.size(); iat++)
        if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
          stored_value_ +=
              PP[iat]->evaluatePairPotentialWithForces(P, vp_ ? makeNullableRef<ProbeParticleSet>(*vp_) : std::nullopt, ion_pset_ptr,
                                             iat, psi, jel, pair_separation[iat], -pair_displacements[iat], ion_forces_[iat], PulayCorrection);
    }
  }

  direct_terms -= ion_forces_;
  basis_terms -= PulayCorrection;
}

void PseudoCoreOperator::computeElecTmoves(TrialWF& psi,
                                                ParticleSystem& P,
                                                const int anchor_elec,
                                                std::vector<TmoveRecord>& tmove_knot_data)
{
  tmove_knot_data.clear();
  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = pair_dist_table.distanceRowAt(anchor_elec);
  const auto& pair_displacements   = pair_dist_table.getShiftRow(anchor_elec);
  for (const int iat : ion_neighbors.getNearIons(anchor_elec))
    PP[iat]->evaluatePairPotential(P, vp_ ? makeNullableRef<ProbeParticleSet>(*vp_) : std::nullopt, iat, psi, anchor_elec,
                         pair_separation[iat], -pair_displacements[iat], tmove_knot_data, det_localize);
}

void PseudoCoreOperator::evaluatePairBatch(const RefListWithHead<PseudoCoreComponent>& nonlocal_term_list,
                                           const RefListWithHead<ParticleSystem>& particle_set_list,
                                           RefList<ProbeParticleSet>& vp_group,
                                           const RefListWithHead<TrialWF>& trial_wf_list,
                                           const RefList<const IonPairJob<WorkFloat>>& job_list,
                                           const RefList<std::vector<TmoveRecord>>& tmove_list,
                                           bool collect_tmoves,
                                           std::vector<WorkFloat>& pair_potentials)
{
  if (vp_)
  {
    PseudoCoreComponent::batch_evaluatePairPotential(nonlocal_term_list, particle_set_list, {*vp_, std::move(vp_group)},
                                                     trial_wf_list, job_list, pair_potentials, tmove_list,
                                                     batch_scratch_handle_.fetchResource().resource_bundle, det_localize);
    return;
  }

  for (size_t j = 0; j < nonlocal_term_list.size(); j++)
  {
    const IonPairJob<WorkFloat>& job = job_list[j];
    pair_potentials[j] =
        nonlocal_term_list[j].evaluatePairPotential(particle_set_list[j], std::nullopt, job.ion_ordinal, trial_wf_list[j],
                                                    job.electron_slot, job.pair_dist, job.ion_electron_offset,
                                                    collect_tmoves ? makeNullableRef<std::vector<TmoveRecord>>(tmove_list[j])
                                                                   : std::nullopt,
                                                    det_localize);
  }
}

int PseudoCoreOperator::makeTmovesPbyP(TrialWF& psi, ParticleSystem& P, TmoveOperator& nonlocal_mover)
{
  auto& rng_ref(*rngSource);
  auto& tmoveOps = nonlocal_mover;

  int AcceptedTmoveCount = 0;
  if (nonlocal_mover.nonlocalMoveMode() == NonlocalMoveMode::V0)
  {
    const TmoveRecord* pickedTmove = tmoveOps.pickTmove(rng_ref(), tmove_all_);
    if (pickedTmove)
    {
      const int iat = pickedTmove->PID;
      psi.setupGroup(P, P.getGroupIndex(iat));
      SpatialDeriv single_move_gradient;
      if (P.proposeCheckedMove(iat, pickedTmove->NodeSpacing) && psi.computeRatioGrad(P, iat, single_move_gradient) != ValueType(0))
      {
        psi.commitMove(P, iat, true);
        P.commitMove(iat);
        AcceptedTmoveCount++;
      }
    }
  }
  else if (nonlocal_mover.nonlocalMoveMode() == NonlocalMoveMode::V1)
  {
    SpatialDeriv single_move_gradient;
    std::vector<TmoveRecord> tmove_knot_data;
    for (int ig = 0; ig < P.species_total(); ++ig)
    {
      psi.setupGroup(P, ig);
      for (int iat = P.first(ig); iat < P.last(ig); ++iat)
      {
        computeElecTmoves(psi, P, iat, tmove_knot_data);
        const TmoveRecord* pickedTmove = tmoveOps.pickTmove(rng_ref(), tmove_knot_data);
        if (!pickedTmove)
          continue;
        if (P.proposeCheckedMove(iat, pickedTmove->NodeSpacing) && psi.computeRatioGrad(P, iat, single_move_gradient) != ValueType(0))
        {
          psi.commitMove(P, iat, true);
          P.commitMove(iat);
          AcceptedTmoveCount++;
        }
      }
    }
  }
  else if (nonlocal_mover.nonlocalMoveMode() == NonlocalMoveMode::V3)
  {
    tmove_affected_flags.assign(P.particleCount(), false);
    tmoveOps.bucketByElec(P.particleCount(), tmove_all_);
    SpatialDeriv single_move_gradient;
    std::vector<TmoveRecord> tmove_knot_data;
    for (int ig = 0; ig < P.species_total(); ++ig)
    {
      psi.setupGroup(P, ig);
      for (int iat = P.first(ig); iat < P.last(ig); ++iat)
      {
        const TmoveRecord* pickedTmove;
        if (tmove_affected_flags[iat])
        {
          computeElecTmoves(psi, P, iat, tmove_knot_data);
          pickedTmove = tmoveOps.pickTmove(rng_ref(), tmove_knot_data);
        }
        else
          pickedTmove = tmoveOps.pickTmove(rng_ref(), iat);
        if (!pickedTmove)
          continue;
        if (P.proposeCheckedMove(iat, pickedTmove->NodeSpacing) && psi.computeRatioGrad(P, iat, single_move_gradient) != ValueType(0))
        {
          psi.commitMove(P, iat, true);
          ion_neighbors.updateNeighborFlags(P.getCrossDistTable(distTableIndex), iat, tmove_affected_flags);
          P.commitMove(iat);
          AcceptedTmoveCount++;
        }
      }
    }
  }

  if (AcceptedTmoveCount > 0)
  {
    psi.finishUpdates();
    P.endSingleMoves(true);
  }

  return AcceptedTmoveCount;
}

std::vector<int> PseudoCoreOperator::batch_makeTmovesPbyP(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                               const RefListWithHead<TrialWF>& wavefunction_batch,
                                                               const RefListWithHead<ParticleSystem>& particle_sets,
                                                               TmoveOperator& nonlocal_mover)
{
  const size_t nw = operator_batch.size();
  std::vector<int> accepted_updates(nw, 0);

  if (nonlocal_mover.nonlocalMoveMode() != NonlocalMoveMode::V1)
  {
    for (size_t iw = 0; iw < nw; iw++)
      accepted_updates[iw] =
          operator_batch.getDowncastElement<PseudoCoreOperator>(iw).makeTmovesPbyP(wavefunction_batch[iw], particle_sets[iw], nonlocal_mover);
    return accepted_updates;
  }

  auto& O_head           = operator_batch.getDowncastHead<PseudoCoreOperator>();
  ParticleSystem& pset_head = particle_sets.getHead();

  std::vector<std::vector<TmoveRecord>> tmove_knot_data(nw);
  std::vector<std::vector<IonPairJob<WorkFloat>>> elec_job_lists(nw);

  auto pseudo_comp_iter = std::find_if(O_head.RadialSet.begin(), O_head.RadialSet.end(), [](auto& ptr) { return bool(ptr); });
  assert(pseudo_comp_iter != std::end(O_head.RadialSet));

  Table2D<WorkFloatType> rng_samples(nw, pset_head.particleCount());
  for (int iw = 0; iw < rng_samples.rows(); iw++)
  {
    auto& O = operator_batch.getDowncastElement<PseudoCoreOperator>(iw);
    for (int jel = 0; jel < rng_samples.cols(); jel++)
      rng_samples[iw][jel] = (*O.rngSource)();
  }

  RefListWithHead<PseudoCoreComponent> nonlocal_term_list(**pseudo_comp_iter);
  RefListWithHead<ParticleSystem> particle_set_list(pset_head);
  RefListWithHead<TrialWF> trial_wf_list(wavefunction_batch.getHead());
  RefList<const IonPairJob<WorkFloat>> job_list;
  RefList<std::vector<TmoveRecord>> tmove_xy_ref_list;
  RefList<ProbeParticleSet> vp_group;
  std::vector<WorkFloat> pair_potentials(nw);

  nonlocal_term_list.reserve(nw);
  particle_set_list.reserve(nw);
  trial_wf_list.reserve(nw);
  job_list.reserve(nw);
  tmove_xy_ref_list.reserve(nw);

  auto gather_electron_jobs = [&](const int jel) {
    size_t max_job_count = 0;
    for (size_t iw = 0; iw < nw; iw++)
    {
      auto& O = operator_batch.getDowncastElement<PseudoCoreOperator>(iw);
      const ParticleSystem& P(particle_sets[iw]);
      auto& elec_jobs = elec_job_lists[iw];
      elec_jobs.clear();
      tmove_knot_data[iw].clear();
      const auto& pair_dist_table    = P.getCrossDistTable(O.distTableIndex);
      const auto& pair_separation    = pair_dist_table.distanceRowAt(jel);
      const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
      for (const int iat : O.ion_neighbors.getNearIons(jel))
        elec_jobs.emplace_back(iat, jel, pair_separation[iat], -pair_displacements[iat]);
      max_job_count = std::max(max_job_count, elec_jobs.size());
    }
    return max_job_count;
  };

  auto accept_electron_moves = [&](const int jel) {
    for (size_t iw = 0; iw < nw; iw++)
    {
      const TmoveRecord* pickedTmove = nonlocal_mover.pickTmove(rng_samples[iw][jel], tmove_knot_data[iw]);
      if (!pickedTmove)
        continue;
      TrialWF& psi      = wavefunction_batch[iw];
      ParticleSystem& P = particle_sets[iw];
      SpatialDeriv single_move_gradient;
      if (P.proposeCheckedMove(jel, pickedTmove->NodeSpacing) && psi.computeRatioGrad(P, jel, single_move_gradient) != ValueType(0))
      {
        psi.commitMove(P, jel, true);
        P.commitMove(jel);
        accepted_updates[iw]++;
      }
    }
  };

  for (int ig = 0; ig < pset_head.species_total(); ++ig)
  {
    TrialWF::batch_setupGroup(wavefunction_batch, particle_sets, ig);

    for (int jel = pset_head.first(ig); jel < pset_head.last(ig); ++jel)
    {
      const size_t max_job_count = gather_electron_jobs(jel);

      for (size_t job_index = 0; job_index < max_job_count; job_index++)
      {
        nonlocal_term_list.clear();
        particle_set_list.clear();
        trial_wf_list.clear();
        job_list.clear();
        tmove_xy_ref_list.clear();
        vp_group.clear();
        vp_group.reserve(nw);
        for (size_t iw = 0; iw < nw; iw++)
        {
          auto& O = operator_batch.getDowncastElement<PseudoCoreOperator>(iw);
          if (job_index < elec_job_lists[iw].size())
          {
            const auto& job = elec_job_lists[iw][job_index];
            nonlocal_term_list.push_back(*O.PP[job.ion_ordinal]);
            particle_set_list.push_back(particle_sets[iw]);
            if (O.vp_)
              vp_group.push_back(*O.vp_);
            trial_wf_list.push_back(wavefunction_batch[iw]);
            job_list.push_back(job);
            tmove_xy_ref_list.push_back(tmove_knot_data[iw]);
          }
        }

        O_head.evaluatePairBatch(nonlocal_term_list, particle_set_list, vp_group, trial_wf_list, job_list, tmove_xy_ref_list, true,
                                 pair_potentials);
      }

      accept_electron_moves(jel);
    }
  }

  for (size_t iw = 0; iw < nw; iw++)
    if (accepted_updates[iw] > 0)
    {
      wavefunction_batch[iw].finishUpdates();
      particle_sets[iw].endSingleMoves(true);
    }

  return accepted_updates;
}

std::unique_ptr<HamiltonianTerm> PseudoCoreOperator::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{ return std::make_unique<PseudoCoreOperator>(*this, qp); }

void PseudoCoreOperator::attachGroupComponent(int speciesOrdinal, std::unique_ptr<PseudoCoreComponent>&& short_pot)
{
  for (int iat = 0; iat < PP.size(); iat++)
    if (IonSetRef.SpeciesIndex[iat] == speciesOrdinal)
      PP[iat] = short_pot.get();
  RadialSet[speciesOrdinal] = std::move(short_pot);
}

void PseudoCoreOperator::registerResources(WorkspacePool& resource_bundle) const
{
  auto fresh_workspace = std::make_unique<PseudoCoreBatchResource>();
  if (vp_)
    vp_->registerResources(fresh_workspace->resource_bundle);
  auto resource_slot = resource_bundle.registerWorkspace(std::move(fresh_workspace));
}

void PseudoCoreOperator::borrowResource(WorkspacePool& resource_bundle,
                                          const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head          = operator_batch.getDowncastHead<PseudoCoreOperator>();
  O_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<PseudoCoreBatchResource>();
}

void PseudoCoreOperator::returnResource(WorkspacePool& resource_bundle,
                                          const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head = operator_batch.getDowncastHead<PseudoCoreOperator>();
  resource_bundle.returnWorkspace(O_head.batch_scratch_handle_);
}

}

namespace simlib
{
PseudoCoreOperator::Result_t PseudoCoreOperator::evaluateValueWithParamDerivs(TrialWF& psi,
                                                                               ParticleSystem& P,
                                                                               const TunableParamSet& optimizable_params,
                                                                               const Vector<ValueType>& logpsi_param_derivs,
                                                                               Vector<ValueType>& param_deriv_local_op)
{
  stored_value_ = 0.0;
  for (int ipp = 0; ipp < RadialSet.size(); ipp++)
    if (RadialSet[ipp])
      RadialSet[ipp]->rotateKnotGrid(drawOrientationTensor(*rngSource));

  const auto& pair_dist_table = P.getCrossDistTable(distTableIndex);
  for (int jel = 0; jel < P.particleCount(); jel++)
  {
    const auto& pair_separation  = pair_dist_table.distanceRowAt(jel);
    const auto& pair_displacements = pair_dist_table.getShiftRow(jel);
    for (int iat = 0; iat < PP.size(); iat++)
      if (PP[iat] != nullptr && pair_separation[iat] < PP[iat]->radiusBound())
        stored_value_ +=
            PP[iat]->evaluateValueWithParamDerivs(P, vp_ ? makeNullableRef<ProbeParticleSet>(*vp_) : std::nullopt,

                                                 iat, psi, jel, pair_separation[iat], -pair_displacements[iat], optimizable_params, logpsi_param_derivs, param_deriv_local_op);
  }
  return stored_value_;
}

PseudoCoreComponent::WorkFloatType PseudoCoreComponent::evaluateValueWithParamDerivs(
    ParticleSystem& W,
    const NullableRef<ProbeParticleSet> vp,
    int iat,
    TrialWF& psi,
    int iel,
    WorkFloatType r,
    const PointVec& dr,
    const TunableParamSet& optimizable_params,
    const Vector<ValueType>& logpsi_param_derivs,
    Vector<ValueType>& param_deriv_local_op)
{
  const size_t active_var_count = optimizable_params.optimizable_var_count();
  ratio_derivs.resize(angular_sample_total, active_var_count);
  vp_logderiv.resize(logpsi_param_derivs.size());

  prepareKnotShiftsAndPotentials(r, dr, quad_displacement_, knot_potentials_);

  if (vp)
  {
    ProbeParticleSet& virtual_set(*vp);
    virtual_set.proposeMoves(W, iel, quad_displacement_, true, iat);
    for (int j = 0; j < angular_sample_total; j++)
      knot_weights[j] = static_cast<ValueType>(knot_potentials_[j]);
    psi.computeWeightedDerivRatios(virtual_set, optimizable_params, knot_weights, psi_ratio_nonfermion, param_deriv_local_op);

    WorkFloatType pair_energy(0);
    for (int j = 0; j < angular_sample_total; j++)
      pair_energy += std::real(knot_potentials_[j] * psi_ratio_nonfermion[j]);
    return pair_energy;
  }
  else
  {
    for (int j = 0; j < angular_sample_total; j++)
    {
      W.proposeMove(iel, quad_displacement_[j]);
      psi_ratio_nonfermion[j] = psi.computeRatio(W, iel);
      psi.commitMove(W, iel);
      W.commitMove(iel);

      std::fill(vp_logderiv.begin(), vp_logderiv.end(), 0.0);
      psi.collectOptimizerDerivsWF(W, optimizable_params, vp_logderiv);
      for (int v = 0; v < vp_logderiv.size(); ++v)
        ratio_derivs(j, v) = vp_logderiv[v] - logpsi_param_derivs[v];

      W.proposeMove(iel, -quad_displacement_[j]);
      psi.computeRatio(W, iel);
      psi.commitMove(W, iel);
      W.commitMove(iel);
    }
  }

  WorkFloatType pair_energy(0);
  for (int j = 0; j < angular_sample_total; j++)
  {
    knot_weights[j] = knot_potentials_[j] * psi_ratio_nonfermion[j];
    pair_energy += std::real(knot_weights[j]);
  }

  BLAS::mat_vec_mul('N', active_var_count, angular_sample_total, 1.0, ratio_derivs.data(), active_var_count, knot_weights.data(), 1, 1.0, param_deriv_local_op.data(), 1);

  return pair_energy;
}

}

