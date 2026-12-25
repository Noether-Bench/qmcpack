

#include "SpatialSets/Distances/SeparationTable.h"
#include "PseudoCoreComponent.h"
#include "MCHamiltonians/IonPairJob.h"
#include "TmoveRecord.h"
#include "type_traits/CoerceToReal.h"

namespace simlib
{
namespace
{
using RatioList = RefList<std::vector<MCTraits::ValueType>>;

void computeQuadratureRatios(const RefListWithHead<TrialWF>& trial_wf_list,
                             const RefListWithHead<const ProbeParticleSet>& virtual_list,
                             RatioList& wf_ratios_list,
                             RatioList& det_ratios_list,
                             bool use_tmove_dla,
                             bool det_localize)
{
  if (!use_tmove_dla)
  {
    if (det_localize)
      TrialWF::batch_computeRatios(trial_wf_list, virtual_list, wf_ratios_list, TrialWF::ComponentFilter::FERMION_ONLY);
    else
      TrialWF::batch_computeRatios(trial_wf_list, virtual_list, wf_ratios_list);
    return;
  }

  TrialWF::batch_computeRatios(trial_wf_list, virtual_list, det_ratios_list, TrialWF::ComponentFilter::FERMION_ONLY);
  TrialWF::batch_computeRatios(trial_wf_list, virtual_list, wf_ratios_list, TrialWF::ComponentFilter::NON_FERMION_ONLY);
  for (size_t i = 0; i < wf_ratios_list.size(); i++)
  {
    std::vector<MCTraits::ValueType>& quad_ratios           = wf_ratios_list[i];
    const std::vector<MCTraits::ValueType>& quad_det_ratios = det_ratios_list[i];
    for (int j = 0; j < quad_ratios.size(); j++)
      quad_ratios[j] *= quad_det_ratios[j];
  }
}
} // namespace

PseudoCoreComponent::PseudoCoreComponent() : max_l(0), nonlocal_channel_total(0), angular_sample_total(0), CutoffRadius(-1), grid_rotation_flag_(true) {}

PseudoCoreComponent::PseudoCoreComponent(const PseudoCoreComponent& source_component, const ParticleSystem& particle_set)
    : PseudoCoreComponent(source_component)
{
  for (int i = 0; i < source_component.radial_pots.size(); ++i)
    radial_pots[i] = source_component.radial_pots[i]->makeReplica();
}

PseudoCoreComponent::~PseudoCoreComponent()
{
  for (int ip = 0; ip < radial_pots.size(); ip++)
    delete radial_pots[ip];
}

void PseudoCoreComponent::set_grid_jitter(bool grid_rotation_on) { grid_rotation_flag_ = grid_rotation_on; }

void PseudoCoreComponent::add(int l, RadialSplinePotential* pp)
{
  channel_angmom_m.push_back(l);
  angular_weights_m.push_back(static_cast<WorkFloatType>(2 * l + 1));
  radial_pots.push_back(pp);
}

void PseudoCoreComponent::resize_work_arrays(int n, int m, int l)
{
  psi_ratio_nonfermion.resize(n);
  psi_ratio_fermion.resize(n);
  psi_ratio_grad.resize(n);
  quad_displacement_.resize(n);
  cos_gradient.resize(n);
  wf_gradient.resize(n);
  knot_potentials_.resize(n);
  radial_pot.resize(m);
  radial_pot_deriv.resize(m);
  radial_pot_grad.resize(m);
  knot_weights.resize(n);
  leg_val.resize(l + 1, 1.0);
  leg_deriv.resize(l + 2, 0.0);
  rot_knot_grid_m.resize(n);
  nonlocal_channel_total = radial_pots.size();
  angular_sample_total    = sphere_xyz_m.size();

  rot_knot_grid_m = sphere_xyz_m;

  if (max_l)
  {
    if (max_l > 7)
    {
      RUN_ABORT("Increase the maximum azimuthal momentum implemented.");
    }
    for (int nl = 0; nl < max_l; nl++)
    {
      RecurCoef1[nl] = static_cast<WorkFloatType>(2 * nl + 1);
      RecurCoef2[nl] = 1.0e0 / static_cast<WorkFloatType>(nl + 1);
    }
  }
}

void PseudoCoreComponent::print(std::ostream& os)
{
  os << "    Maximum azimuthal reciprocal_profile = " << max_l << std::endl;
  os << "    Number of non-relative_expr channels = " << nonlocal_channel_total << std::endl;
  for (int l = 0; l < nonlocal_channel_total; l++)
    os << "       l(" << l << ")=" << channel_angmom_m[l] << std::endl;
  os << "    Cutoff reach_dist = " << CutoffRadius << std::endl;
  os << "    Number of spherical integration grid anchor_points = " << angular_sample_total << std::endl;
  if (outputControl.isEnabled(LogLevel::DEBUG))
  {
    os << "    Spherical grid and weight_values: " << std::endl;
    for (int ik = 0; ik < angular_sample_total; ik++)
      os << "       " << sphere_xyz_m[ik] << std::setw(20) << knot_weights_m[ik] << std::endl;
  }
}

PseudoCoreComponent::WorkFloatType PseudoCoreComponent::evaluatePairPotential(ParticleSystem& W,
                                                                 const NullableRef<ProbeParticleSet> vp,
                                                                 int iat,
                                                                 TrialWF& psi,
                                                                 int iel,
                                                                 WorkFloatType r,
                                                                 const PointVec& dr,
                                                                 const NullableRef<std::vector<TmoveRecord>> tmove_knot_data,
                                                                 bool det_localize)
{
  prepareKnotShiftsAndPotentials(r, dr, quad_displacement_, knot_potentials_);
  const bool use_tmove_dla = tmove_knot_data && det_localize;

  if (vp)
  {
    ProbeParticleSet& virtual_set(*vp);
    virtual_set.proposeMoves(W, iel, quad_displacement_, true, iat);
    if (use_tmove_dla)
    {
      psi.computeRatios(virtual_set, psi_ratio_fermion, TrialWF::ComponentFilter::FERMION_ONLY);
      psi.computeRatios(virtual_set, psi_ratio_nonfermion, TrialWF::ComponentFilter::NON_FERMION_ONLY);
      for (int j = 0; j < angular_sample_total; j++)
        psi_ratio_nonfermion[j] *= psi_ratio_fermion[j];
    }
    else if (det_localize)
      psi.computeRatios(virtual_set, psi_ratio_nonfermion, TrialWF::ComponentFilter::FERMION_ONLY);
    else
      psi.computeRatios(virtual_set, psi_ratio_nonfermion);
  }
  else
  {
    for (int j = 0; j < angular_sample_total; j++)
    {
      W.proposeMove(iel, quad_displacement_[j], false);
      if (use_tmove_dla)
      {
        psi_ratio_fermion[j] = psi.computeRatio(W, iel, TrialWF::ComponentFilter::FERMION_ONLY);
        psi_ratio_nonfermion[j]     = psi_ratio_fermion[j] * psi.computeRatio(W, iel, TrialWF::ComponentFilter::NON_FERMION_ONLY);
      }
      else if (det_localize)
        psi_ratio_nonfermion[j] = psi.computeRatio(W, iel, TrialWF::ComponentFilter::FERMION_ONLY);
      else
        psi_ratio_nonfermion[j] = psi.computeRatio(W, iel);
      W.discardMove(iel);
      psi.clearPhaseDiff();
    }
  }

  const auto pair_energy = sumKnotPotentials(knot_potentials_, use_tmove_dla);

  if (tmove_knot_data)
    appendTmoveKnotData(iel, *tmove_knot_data);

  return pair_energy;
}

void PseudoCoreComponent::batch_evaluatePairPotential(const RefListWithHead<PseudoCoreComponent>& nonlocal_term_list,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const RefListWithHead<ProbeParticleSet>& vp_group,
                                          const RefListWithHead<TrialWF>& trial_wf_list,
                                          const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                          std::vector<WorkFloatType>& pair_potentials,
                                          const RefList<std::vector<TmoveRecord>>& tmove_knot_data_list,
                                          WorkspacePool& resource_bundle,
                                          bool det_localize)
{
  const bool use_tmove_dla = (!tmove_knot_data_list.empty()) && det_localize;

  RefList<const std::vector<PointVec>> pos_deltas_list;
  RefList<std::vector<ValueType>> wf_ratios_list;
  RefList<std::vector<ValueType>> det_ratios_list;
  RefListWithHead<const ProbeParticleSet> const_virtual_list(vp_group.getHead());
  pos_deltas_list.reserve(nonlocal_term_list.size());
  wf_ratios_list.reserve(nonlocal_term_list.size());
  det_ratios_list.reserve(nonlocal_term_list.size());
  const_virtual_list.reserve(vp_group.size());

  for (size_t i = 0; i < nonlocal_term_list.size(); i++)
  {
    PseudoCoreComponent& axis_coord(nonlocal_term_list[i]);
    const IonPairJob<WorkFloatType>& job = nlpp_job_list[i];

    axis_coord.prepareKnotShiftsAndPotentials(job.pair_dist, job.ion_electron_offset, axis_coord.quad_displacement_,
                                                              axis_coord.knot_potentials_);

    pos_deltas_list.push_back(axis_coord.quad_displacement_);
    wf_ratios_list.push_back(axis_coord.psi_ratio_nonfermion);
    det_ratios_list.push_back(axis_coord.psi_ratio_fermion);
    const_virtual_list.push_back(vp_group[i]);
  }

  WorkspaceTeamLock<ProbeParticleSet> vset_resource_guard(resource_bundle, vp_group);

  ProbeParticleSet::batchProposeMoves(vp_group, particle_sets, pos_deltas_list, nlpp_job_list, true);

  computeQuadratureRatios(trial_wf_list, const_virtual_list, wf_ratios_list, det_ratios_list, use_tmove_dla, det_localize);

  for (size_t i = 0; i < particle_sets.size(); i++)
  {
    PseudoCoreComponent& axis_coord(nonlocal_term_list[i]);
    pair_potentials[i] = axis_coord.sumKnotPotentials(axis_coord.knot_potentials_, use_tmove_dla);
  }

  if (tmove_knot_data_list.empty())
    return;

  assert(tmove_knot_data_list.size() == nonlocal_term_list.size());
  for (size_t i = 0; i < particle_sets.size(); i++)
    nonlocal_term_list[i].appendTmoveKnotData(nlpp_job_list[i].get().electron_slot, tmove_knot_data_list[i]);
}

PseudoCoreComponent::WorkFloatType PseudoCoreComponent::evaluatePairPotentialWithForces(ParticleSystem& W,
                                                                           const NullableRef<ProbeParticleSet> vp,
                                                                           int iat,
                                                                           TrialWF& psi,
                                                                           int iel,
                                                                           WorkFloatType r,
                                                                           const PointVec& dr,
                                                                           PointVec& ion_force_out)
{
  constexpr WorkFloatType cnil(0);
  constexpr WorkFloatType cunit(1);

  for (int j = 0; j < angular_sample_total; j++)
    assert(std::abs(std::sqrt(dot(rot_knot_grid_m[j], rot_knot_grid_m[j])) - 1) <
           100 * std::numeric_limits<WorkFloatType>::epsilon());


  for (int j = 0; j < angular_sample_total; j++)
    quad_displacement_[j] = r * rot_knot_grid_m[j] - dr;

  SpatialDeriv ratio_grad_work_(0);
  PointVec real_grad_work_(0);

  PointVec pot_grad_accum_(0);
  PointVec leg_grad_accum_(0);
  PointVec wfn_grad_accum_(0);

  if (vp)
  {
    RUN_ABORT("PseudoCoreComponent::evaluatePairPotentialWithForces(...): Forces not implemented with virtual particle moves\n");
    ProbeParticleSet& virtual_set(*vp);
    virtual_set.proposeMoves(W, iel, quad_displacement_, true, iat);
    psi.computeRatios(virtual_set, psi_ratio_nonfermion);
  }
  else
  {
    for (int j = 0; j < angular_sample_total; j++)
    {
      W.proposeMove(iel, quad_displacement_[j], false);
      psi_ratio_nonfermion[j] = psi.computeRatioGrad(W, iel, ratio_grad_work_);
      ratio_grad_work_ *= psi_ratio_nonfermion[j];
#if defined(MC_COMPLEX)
      coerceToReal(ratio_grad_work_, psi_ratio_grad[j]);
#else
      psi_ratio_grad[j] = ratio_grad_work_;
#endif
      W.discardMove(iel);
      psi.clearPhaseDiff();
    }
  }

  for (int j = 0; j < angular_sample_total; j++)
    psi_ratio_nonfermion[j] *= knot_weights_m[j];

  WorkFloatType spline_second_deriv(0);

  const WorkFloatType inv_radius = cunit / r;

  for (int ip = 0; ip < nonlocal_channel_total; ip++)
  {
    radial_pot[ip]  = radial_pots[ip]->evaluateSpline(r, radial_pot_deriv[ip], spline_second_deriv) * angular_weights_m[ip];
    radial_pot_grad[ip] = radial_pot_deriv[ip] * dr * angular_weights_m[ip] * inv_radius;
  }

  WorkFloatType pair_energy = 0;
  for (int j = 0; j < angular_sample_total; j++)
  {
    WorkFloatType zz        = dot(dr, rot_knot_grid_m[j]) * inv_radius;
    PointVec perp_knot_vec = rot_knot_grid_m[j] - zz * dr * inv_radius;

    cos_gradient[j] = inv_radius * perp_knot_vec;

    WorkFloatType radial_dot_grad = dot(psi_ratio_grad[j], rot_knot_grid_m[j]);
    wf_gradient[j]           = psi_ratio_grad[j] - dr * (radial_dot_grad * inv_radius);
    wf_gradient[j] *= knot_weights_m[j];

    leg_val[0]  = cunit;
    leg_deriv[0] = cnil;

    WorkFloatType leg_val_prev  = cnil;
    WorkFloatType leg_deriv_prev = cnil;

    for (int l = 0; l < max_l; l++)
    {
      leg_val[l + 1] = (RecurCoef1[l] * zz * leg_val[l] - l * leg_val_prev) * RecurCoef2[l];

      leg_deriv[l + 1] = (RecurCoef1[l] * (zz * leg_deriv[l] + leg_val[l]) - l * leg_deriv_prev) * RecurCoef2[l];

      leg_val_prev  = leg_val[l];
      leg_deriv_prev = leg_deriv[l];
    }

    WorkFloatType channel_sum = cnil;
    pot_grad_accum_   = 0;
    leg_grad_accum_ = 0;
    wfn_grad_accum_   = 0;

    for (int l = 0; l < nonlocal_channel_total; l++)
    {
      channel_sum += radial_pot[l] * leg_val[channel_angmom_m[l]];
      pot_grad_accum_ += radial_pot_grad[l] * leg_val[channel_angmom_m[l]] * std::real(psi_ratio_nonfermion[j]);
      leg_grad_accum_ += radial_pot[l] * leg_deriv[channel_angmom_m[l]] * cos_gradient[j] * std::real(psi_ratio_nonfermion[j]);
      wfn_grad_accum_ += radial_pot[l] * leg_val[channel_angmom_m[l]] * wf_gradient[j];
    }
    knot_potentials_[j] = channel_sum * std::real(psi_ratio_nonfermion[j]);
    pair_energy += knot_potentials_[j];
    ion_force_out += pot_grad_accum_ + leg_grad_accum_ - wfn_grad_accum_;
  }

  return pair_energy;
}

PseudoCoreComponent::WorkFloatType PseudoCoreComponent::evaluatePairPotentialWithForces(ParticleSystem& W,
                                                                           const NullableRef<ProbeParticleSet> vp,
                                                                           ParticleSystem& ion_pset_ptr,
                                                                           int iat,
                                                                           TrialWF& psi,
                                                                           int iel,
                                                                           WorkFloatType r,
                                                                           const PointVec& dr,
                                                                           PointVec& ion_force_out,
                                                                           ParticleSystem::ParticleCoordList& basis_terms)
{
  constexpr WorkFloatType cnil(0);
  constexpr WorkFloatType cunit(1);

  for (int j = 0; j < angular_sample_total; j++)
    assert(std::abs(std::sqrt(dot(rot_knot_grid_m[j], rot_knot_grid_m[j])) - 1) <
           100 * std::numeric_limits<WorkFloatType>::epsilon());

  for (int j = 0; j < angular_sample_total; j++)
    quad_displacement_[j] = r * rot_knot_grid_m[j] - dr;

  SpatialDeriv ratio_grad_work_(0);
  PointVec real_grad_work_(0);

  PointVec pot_grad_accum_(0);
  PointVec leg_grad_accum_(0);
  PointVec wfn_grad_accum_(0);

  ParticleSystem::ParticleCoordList ref_ion_grads;
  ParticleSystem::ParticleCoordList ion_grad_accum_;
  std::vector<ParticleSystem::ParticleCoordList> knot_ion_grads(angular_sample_total);

  SpatialDeriv ion_grad_work_(0);
  ref_ion_grads.resize(ion_pset_ptr.particleCount());
  ion_grad_accum_.resize(ion_pset_ptr.particleCount());
  for (size_t j = 0; j < angular_sample_total; j++)
    knot_ion_grads[j].resize(ion_pset_ptr.particleCount());

  if (vp)
  {
    RUN_ABORT("PseudoCoreComponent::evaluatePairPotentialWithForces(...): Forces not implemented with virtual particle moves\n");
    ProbeParticleSet& virtual_set(*vp);
    virtual_set.proposeMoves(W, iel, quad_displacement_, true, iat);
    psi.computeRatios(virtual_set, psi_ratio_nonfermion);
  }
  else
  {
    for (int j = 0; j < angular_sample_total; j++)
    {
      W.proposeMove(iel, quad_displacement_[j], false);
      psi_ratio_nonfermion[j] = psi.computeRatioGrad(W, iel, ratio_grad_work_);
      ratio_grad_work_ *= psi_ratio_nonfermion[j];
#if defined(MC_COMPLEX)
      coerceToReal(ratio_grad_work_, psi_ratio_grad[j]);
#else
      psi_ratio_grad[j] = ratio_grad_work_;
#endif
      W.discardMove(iel);
      psi.clearPhaseDiff();
    }
  }

  for (int j = 0; j < angular_sample_total; j++)
    psi_ratio_nonfermion[j] *= knot_weights_m[j];

  WorkFloatType spline_second_deriv(0);

  const WorkFloatType inv_radius = cunit / r;

  for (int ip = 0; ip < nonlocal_channel_total; ip++)
  {
    radial_pot[ip]  = radial_pots[ip]->evaluateSpline(r, radial_pot_deriv[ip], spline_second_deriv) * angular_weights_m[ip];
    radial_pot_grad[ip] = radial_pot_deriv[ip] * dr * angular_weights_m[ip] * inv_radius;
  }

  for (size_t jat = 0; jat < ion_pset_ptr.particleCount(); jat++)
  {
    coerceToReal(psi.computeSourceGradient(W, ion_pset_ptr, jat), ref_ion_grads[jat]);
    pot_grad_accum_ = 0;
    for (size_t j = 0; j < angular_sample_total; j++)
    {
      quad_displacement_[j] = r * rot_knot_grid_m[j] - dr;
      W.proposeMove(iel, quad_displacement_[j]);
      psi.computeRatio(W, iel);
      psi.commitMove(W, iel);
      W.commitMove(iel);

      ion_grad_work_ = psi.computeSourceGradient(W, ion_pset_ptr, jat);
      ion_grad_work_ *= psi_ratio_nonfermion[j];
      coerceToReal(ion_grad_work_, knot_ion_grads[j][jat]);
      quad_displacement_[j] = dr - r * rot_knot_grid_m[j];

      W.proposeMove(iel, quad_displacement_[j]);
      psi.computeRatio(W, iel);
      psi.commitMove(W, iel);
      W.commitMove(iel);
    }
  }

  WorkFloatType pair_energy = 0;
  for (int j = 0; j < angular_sample_total; j++)
  {
    WorkFloatType zz        = dot(dr, rot_knot_grid_m[j]) * inv_radius;
    PointVec perp_knot_vec = rot_knot_grid_m[j] - zz * dr * inv_radius;

    cos_gradient[j] = inv_radius * perp_knot_vec;

    WorkFloatType radial_dot_grad = dot(psi_ratio_grad[j], rot_knot_grid_m[j]);
    wf_gradient[j]           = psi_ratio_grad[j] - dr * (radial_dot_grad * inv_radius);
    wf_gradient[j] *= knot_weights_m[j];

    leg_val[0]  = cunit;
    leg_deriv[0] = cnil;

    WorkFloatType leg_val_prev  = cnil;
    WorkFloatType leg_deriv_prev = cnil;

    for (int l = 0; l < max_l; l++)
    {
      leg_val[l + 1] = (RecurCoef1[l] * zz * leg_val[l] - l * leg_val_prev) * RecurCoef2[l];

      leg_deriv[l + 1] = (RecurCoef1[l] * (zz * leg_deriv[l] + leg_val[l]) - l * leg_deriv_prev) * RecurCoef2[l];

      leg_val_prev  = leg_val[l];
      leg_deriv_prev = leg_deriv[l];
    }

    WorkFloatType channel_sum = cnil;
    pot_grad_accum_   = 0;
    leg_grad_accum_ = 0;
    wfn_grad_accum_   = 0;
    ion_grad_accum_      = 0;

    for (int l = 0; l < nonlocal_channel_total; l++)
    {
      channel_sum += radial_pot[l] * leg_val[channel_angmom_m[l]];
      pot_grad_accum_ += radial_pot_grad[l] * leg_val[channel_angmom_m[l]] * std::real(psi_ratio_nonfermion[j]);
      leg_grad_accum_ += radial_pot[l] * leg_deriv[channel_angmom_m[l]] * cos_gradient[j] * std::real(psi_ratio_nonfermion[j]);
      wfn_grad_accum_ += radial_pot[l] * leg_val[channel_angmom_m[l]] * wf_gradient[j];
      ion_grad_accum_ -= radial_pot[l] * leg_val[channel_angmom_m[l]] * knot_ion_grads[j];
    }
    knot_potentials_[j] = channel_sum * std::real(psi_ratio_nonfermion[j]);
    ion_grad_accum_ += knot_potentials_[j] * ref_ion_grads;
    pair_energy += knot_potentials_[j];
    ion_force_out += pot_grad_accum_ + leg_grad_accum_ - wfn_grad_accum_;
    basis_terms += ion_grad_accum_;
  }

  return pair_energy;
}

void PseudoCoreComponent::accumulateOpMatrixTerm(ParticleSystem& W,
                                                               const int iat,
                                                               const TrialWFDerivEvaluator& psi,
                                                               const int iel,
                                                               const WorkFloatType r,
                                                               const PointVec& dr,
                                                               std::vector<OrbitalValueTable>& B)

{
  using OrbitalValues = ORBITALSet::OrbitalValues;
  const IndexInteger gid        = W.getGroupIndex(iel);
  const IndexInteger sid        = psi.getTrialWFGroupIndex(gid);
  const IndexInteger groupStartIndex = W.first(gid);
  const IndexInteger localElecIndex  = iel - groupStartIndex;

  const IndexInteger orbitalPerSet = psi.setOrbitalTotal(sid);
  OrbitalValues orb_val_row;
  OrbitalValues scratch_row;

  orb_val_row.resize(orbitalPerSet);
  scratch_row.resize(orbitalPerSet);
  prepareKnotShiftsAndPotentials(r, dr, quad_displacement_, knot_potentials_);

  for (int j = 0; j < angular_sample_total; j++)
  {
    W.proposeMove(iel, quad_displacement_[j], false);
    psi.fillElectronRow(W, iel, orb_val_row);
    WorkFloatType jastrow_ratio = psi.computeJastrowRatio(W, iel);
    W.discardMove(iel);

    scratch_row = knot_potentials_[j] * jastrow_ratio * orb_val_row;
    for (int orbital_index = 0; orbital_index < orbitalPerSet; orbital_index++)
      B[sid][localElecIndex][orbital_index] += scratch_row[orbital_index];
  }
}

void PseudoCoreComponent::accumulateOpMatrixStrainTerms(
    ParticleSystem& W,
    ProbeParticleSet& vp,
    const int iat,
    const TrialWFDerivEvaluator& psi,
    const int iel,
    const WorkFloatType r,
    const PointVec& dr,
    std::array<std::vector<OrbitalValueTable>, CORE_DIM * CORE_DIM>& strain_op_matrices)
{
  using OrbitalValues = ORBITALSet::OrbitalValues;
  using OrbitalGradients  = ORBITALSet::OrbitalGradients;

  constexpr WorkFloatType cnil(0);
  constexpr WorkFloatType cunit(1);
  constexpr int strain_count = CORE_DIM * CORE_DIM;

  const IndexInteger gid        = W.getGroupIndex(iel);
  const IndexInteger sid        = psi.getTrialWFGroupIndex(gid);
  const IndexInteger groupStartIndex = W.first(gid);
  const IndexInteger localElecIndex  = iel - groupStartIndex;
  const IndexInteger orbitals_in_set      = psi.setOrbitalTotal(sid);

  ORBITALSet& spo(*psi.getOrbitalSetByName(sid));

  prepareKnotShiftsAndPotentials(r, dr, quad_displacement_, knot_potentials_);

  const WorkFloatType inv_radius             = cunit / r;
  const WorkFloatType strain_inv_radius = inv_radius;

  vp.proposeMoves(W, iel, quad_displacement_, true, iat);
  std::vector<ValueType> jastrow_ratios_all(angular_sample_total);
  std::array<std::vector<ValueType>, strain_count> jastrow_derivs_pure;
  for (auto& d : jastrow_derivs_pure)
    d.resize(angular_sample_total);
  psi.computeJastrowStrainRatiosAll(vp, jastrow_ratios_all, jastrow_derivs_pure);

  std::vector<WorkFloatType> rad_pot_loc(nonlocal_channel_total), rad_pot_deriv_loc(nonlocal_channel_total);
  for (int ip = 0; ip < nonlocal_channel_total; ip++)
  {
    WorkFloatType spline_second_deriv = 0.0;
    rad_pot_loc[ip]         = radial_pots[ip]->evaluateSpline(r, rad_pot_deriv_loc[ip], spline_second_deriv) * angular_weights_m[ip];
  }

  OrbitalValues orb_val_row(orbitals_in_set), laplacian_scratch_row(orbitals_in_set);
  OrbitalGradients orbital_grad_row(orbitals_in_set);
  OrbitalValueTable orb_val_quad(angular_sample_total, orbitals_in_set);
  OrbitalGradTable orbital_grad_quad(angular_sample_total, orbitals_in_set);
  std::vector<SpatialDeriv> jastrow_grad_quad(angular_sample_total);
  std::vector<PointVec> active_knot_pos(angular_sample_total);

  for (int j = 0; j < angular_sample_total; j++)
  {
    W.proposeMove(iel, quad_displacement_[j], false);
    active_knot_pos[j] = W.effectivePos(iel);
    spo.evaluateVdl(W, iel, orb_val_row, orbital_grad_row, laplacian_scratch_row);
    for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
    {
      orb_val_quad(j, orbital_index)     = orb_val_row[orbital_index];
      orbital_grad_quad(j, orbital_index) = orbital_grad_row[orbital_index];
    }
    jastrow_grad_quad[j] = SpatialDeriv(0.0);
    psi.evalJastrowRatioAndGrad(W, iel, jastrow_grad_quad[j]);
    W.discardMove(iel);
  }

  std::vector<WorkFloatType> cos_knot(angular_sample_total);
  Table2D<WorkFloatType> leg_val_quad(angular_sample_total, max_l + 1), leg_deriv_quad(angular_sample_total, max_l + 1);
  for (int j = 0; j < angular_sample_total; j++)
  {
    const PointVec uj = rot_knot_grid_m[j];
    cos_knot[j]          = dot(dr, uj) * inv_radius;

    leg_val[0]            = cunit;
    leg_deriv[0]           = cnil;
    WorkFloatType leg_val_prev  = cnil;
    WorkFloatType leg_deriv_prev = cnil;
    for (int l = 0; l < max_l; l++)
    {
      leg_val[l + 1]  = (RecurCoef1[l] * cos_knot[j] * leg_val[l] - l * leg_val_prev) * RecurCoef2[l];
      leg_deriv[l + 1] = (RecurCoef1[l] * (cos_knot[j] * leg_deriv[l] + leg_val[l]) - l * leg_deriv_prev) * RecurCoef2[l];
      leg_val_prev     = leg_val[l];
      leg_deriv_prev    = leg_deriv[l];
    }
    for (int l = 0; l <= max_l; l++)
    {
      leg_val_quad(j, l)  = leg_val[l];
      leg_deriv_quad(j, l) = leg_deriv[l];
    }
  }
  std::vector<WorkFloatType> strain_term_chan(nonlocal_channel_total), cos_term_chan(nonlocal_channel_total), base_chan_term(nonlocal_channel_total);

  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
    {
      const int comp             = mu * CORE_DIM + nu;
      const WorkFloatType radial_strain_comp = dr[mu] * dr[nu] * strain_inv_radius;
      auto& strain_block                = strain_op_matrices[comp][sid];

      for (int j = 0; j < angular_sample_total; j++)
      {
        const ValueType jastrow_ratio       = jastrow_ratios_all[j];
        const ValueType jastrow_deriv_pure = jastrow_derivs_pure[comp][j];

        const PointVec u   = rot_knot_grid_m[j];
        const WorkFloatType zz = cos_knot[j];

        SpatialDeriv strain_shift_extra(0.0);
        strain_shift_extra[mu] -= r * u[nu];
        for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
          strain_shift_extra[cart_axis] += u[cart_axis] * radial_strain_comp;

        const ValueType extra_jastrow_term = jastrow_ratio * dot(jastrow_grad_quad[j], strain_shift_extra);

        const ValueType jastrow_deriv = jastrow_deriv_pure + extra_jastrow_term;

        const WorkFloatType dcos_strain = u[mu] * dr[nu] * inv_radius - zz * dr[mu] * dr[nu] * inv_radius * inv_radius;

        const PointVec ion_coords = W.R[iel] - dr;

        SpatialDeriv dq(0.0);
        dq[mu] += ion_coords[nu];
        for (int cart_axis = 0; cart_axis < CORE_DIM; ++cart_axis)
          dq[cart_axis] += u[cart_axis] * radial_strain_comp;

        for (int l = 0; l < nonlocal_channel_total; l++)
        {
          const int ang_chan = channel_angmom_m[l];

          strain_term_chan[l] = rad_pot_deriv_loc[l] * radial_strain_comp * leg_val_quad(j, ang_chan) * knot_weights_m[j];

          cos_term_chan[l] = rad_pot_loc[l] * leg_deriv_quad(j, ang_chan) * dcos_strain * knot_weights_m[j];

          base_chan_term[l] = rad_pot_loc[l] * leg_val_quad(j, ang_chan) * knot_weights_m[j];
        }

        for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
        {
          ValueType orbital_term_sum = ValueType(0.0);

          const ValueType orb_val_at = orb_val_quad(j, orbital_index);
          const ValueType phi_deriv_expl = -ValueType(active_knot_pos[j][mu]) * orbital_grad_quad(j, orbital_index)[nu];
          const ValueType phi_deriv_total        = phi_deriv_expl + dot(orbital_grad_quad(j, orbital_index), dq);

          for (int l = 0; l < nonlocal_channel_total; l++)
          {
            orbital_term_sum += ValueType(strain_term_chan[l]) * jastrow_ratio * orb_val_at + ValueType(cos_term_chan[l]) * jastrow_ratio * orb_val_at +
                ValueType(base_chan_term[l]) * jastrow_deriv * orb_val_at + ValueType(base_chan_term[l]) * jastrow_ratio * phi_deriv_total;
          }

          strain_block[localElecIndex][orbital_index] += orbital_term_sum;
        }
      }
    }
}

void PseudoCoreComponent::computeKnotShifts(WorkFloatType r,
                                                              const PointVec& dr,
                                                              std::vector<PointVec>& pos_deltas) const
{
  for (int j = 0; j < angular_sample_total; j++)
    pos_deltas[j] = r * rot_knot_grid_m[j] - dr;
}

void PseudoCoreComponent::computeKnotWeightProducts(WorkFloatType r, const PointVec& dr, std::vector<WorkFloatType>& knot_weight_products)
{
  for (int ip = 0; ip < nonlocal_channel_total; ip++)
    radial_pot[ip] = radial_pots[ip]->evaluateSpline(r) * angular_weights_m[ip];

  constexpr WorkFloatType cnil(0);
  constexpr WorkFloatType cunit(1);

  const WorkFloatType inv_radius = cunit / r;
  for (int j = 0; j < angular_sample_total; j++)
  {
    WorkFloatType zz = dot(dr, rot_knot_grid_m[j]) * inv_radius;
    leg_val[0]           = cunit;
    WorkFloatType leg_val_prev = cnil;
    for (int l = 0; l < max_l; l++)
    {
      leg_val[l + 1] = (RecurCoef1[l] * zz * leg_val[l] - l * leg_val_prev) * RecurCoef2[l];
      leg_val_prev    = leg_val[l];
    }

    WorkFloatType channel_sum = 0.0;
    for (int l = 0; l < nonlocal_channel_total; l++)
      channel_sum += radial_pot[l] * leg_val[channel_angmom_m[l]];

    knot_weight_products[j] = channel_sum * knot_weights_m[j];
  }
}

void PseudoCoreComponent::prepareKnotShiftsAndPotentials(WorkFloatType r,
                                                                           const PointVec& dr,
                                                                           std::vector<PointVec>& pos_deltas,
                                                                           std::vector<WorkFloatType>& knot_weight_products)
{
  computeKnotShifts(r, dr, pos_deltas);
  computeKnotWeightProducts(r, dr, knot_weight_products);
}

void PseudoCoreComponent::accumulateOpMatrixIonDerivTerm(ParticleSystem& W,
                                                                 ParticleSystem& ion_pset_ptr,
                                                                 const int iat,
                                                                 const int source_atom_index,
                                                                 const TrialWFDerivEvaluator& psi,
                                                                 const int iel,
                                                                 const WorkFloatType r,
                                                                 const PointVec& dr,
                                                                 std::vector<std::vector<OrbitalValueTable>>& dB)
{
  using OrbitalValues = ORBITALSet::OrbitalValues;
  using OrbitalGradients  = ORBITALSet::OrbitalGradients;
  constexpr WorkFloatType cnil(0);
  constexpr WorkFloatType cunit(1);

  for (int j = 0; j < angular_sample_total; j++)
    assert(std::abs(std::sqrt(dot(rot_knot_grid_m[j], rot_knot_grid_m[j])) - 1) <
           100 * std::numeric_limits<WorkFloatType>::epsilon());

  for (int j = 0; j < angular_sample_total; j++)
    quad_displacement_[j] = r * rot_knot_grid_m[j] - dr;

  WorkFloatType spline_second_deriv(0);

  const WorkFloatType inv_radius = cunit / r;

  for (int ip = 0; ip < nonlocal_channel_total; ip++)
  {
    radial_pot[ip]  = radial_pots[ip]->evaluateSpline(r, radial_pot_deriv[ip], spline_second_deriv) * angular_weights_m[ip];
    radial_pot_grad[ip] = radial_pot_deriv[ip] * dr * angular_weights_m[ip] * inv_radius;
  }

  const IndexInteger gid        = W.getGroupIndex(iel);
  const IndexInteger sid        = psi.getTrialWFGroupIndex(gid);
  const IndexInteger groupElecIndex = iel - W.first(gid);
  const IndexInteger group_particle_total   = W.last(gid) - W.first(gid);
  const IndexInteger orbitals_in_set      = psi.setOrbitalTotal(sid);
  ORBITALSet& spo(*psi.getOrbitalSetByName(sid));

  WorkFloatType pair_energy = 0;
  OrbitalGradTable orbital_ion_grad_mat;
  OrbitalGradients orbital_ion_grad;
  OrbitalValues phi, orbital_lap;
  OrbitalValueTable orb_val_mat, orbital_lap_mat;
  OrbitalGradTable knot_gradient_table;
  OrbitalGradients orbital_grad_vec;
  OrbitalGradTable wfn_grad_mat;

  ParticleSystem::ParticleDerivVec jastrow_ion_grad_quad;
  jastrow_ion_grad_quad.resize(angular_sample_total);

  wfn_grad_mat.resize(angular_sample_total, orbitals_in_set);

  orbital_ion_grad_mat.resize(angular_sample_total, orbitals_in_set);
  orbital_lap_mat.resize(angular_sample_total, orbitals_in_set);

  orb_val_mat.resize(angular_sample_total, orbitals_in_set);
  knot_gradient_table.resize(angular_sample_total, orbitals_in_set);
  orbital_ion_grad.resize(orbitals_in_set);
  phi.resize(orbitals_in_set);
  orbital_grad_vec.resize(orbitals_in_set);
  orbital_lap.resize(orbitals_in_set);

  OrbitalGradients radial_dot_grad, wfn_grad_row;
  OrbitalGradTable radial_dot_grad_mat;
  OrbitalGradients pot_grad, leg_grad, wfn_grad;
  OrbitalValues potential_prefactor;
  OrbitalGradients leg_deriv_prefactor;
  OrbitalGradients potential_deriv_prefactor;

  potential_prefactor.resize(angular_sample_total);
  leg_deriv_prefactor.resize(angular_sample_total);
  potential_deriv_prefactor.resize(angular_sample_total);

  radial_dot_grad_mat.resize(angular_sample_total, orbitals_in_set);
  wfn_grad_row.resize(orbitals_in_set);
  radial_dot_grad.resize(orbitals_in_set);
  pot_grad.resize(orbitals_in_set);
  leg_grad.resize(orbitals_in_set);
  wfn_grad.resize(orbitals_in_set);

  computeKnotShifts(r, dr, quad_displacement_);
  SpatialDeriv ion_jastrow_ref(0.0);

  ion_jastrow_ref = psi.computeJastrowSourceGrad(W, ion_pset_ptr, source_atom_index);

  for (int j = 0; j < angular_sample_total; j++)
  {
    W.proposeMove(iel, quad_displacement_[j], false);
    W.commitMove(iel);
    jastrow_ion_grad_quad[j] = psi.computeJastrowSourceGrad(W, ion_pset_ptr, source_atom_index);
    W.proposeMove(iel, -quad_displacement_[j], false);
    W.commitMove(iel);
  }

  for (int j = 0; j < angular_sample_total; j++)
  {
    W.proposeMove(iel, quad_displacement_[j], false);
    orbital_ion_grad = 0.0;
    spo.computeGradSourceRow(W, iel, ion_pset_ptr, source_atom_index, orbital_ion_grad);
    SpatialDeriv elec_jastrow_grad(0.0);
    SpatialDeriv ion_jastrow_grad(0.0);

    WorkFloatType jastrow_ratio = psi.evalJastrowRatioAndGrad(W, iel, elec_jastrow_grad);
    ion_jastrow_grad          = psi.computeJastrowSourceGrad(W, ion_pset_ptr, source_atom_index);

    spo.evaluateVdl(W, iel, phi, orbital_grad_vec, orbital_lap);

    if (iat == source_atom_index)
    {
      for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
      {
        orb_val_mat[j][orbital_index] = jastrow_ratio * phi[orbital_index];
        knot_gradient_table[j][orbital_index] = jastrow_ratio * (orbital_grad_vec[orbital_index] + SpatialDeriv(elec_jastrow_grad) * phi[orbital_index]);
        orbital_lap_mat[j][orbital_index] = orbital_lap[orbital_index];
      }
    }
    for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
    {
      orbital_ion_grad_mat[j][orbital_index] = jastrow_ratio * (orbital_ion_grad[orbital_index] + phi[orbital_index] * (SpatialDeriv(jastrow_ion_grad_quad[j]) - ion_jastrow_ref));
    }
    W.discardMove(iel);
  }

  for (int j = 0; j < angular_sample_total; j++)
  {
    WorkFloatType zz        = dot(dr, rot_knot_grid_m[j]) * inv_radius;
    PointVec perp_knot_vec = rot_knot_grid_m[j] - zz * dr * inv_radius;

    cos_gradient[j] = inv_radius * perp_knot_vec;

    leg_val[0]  = cunit;
    leg_deriv[0] = cnil;
    leg_deriv[1] = cunit;

    WorkFloatType leg_val_prev  = cnil;
    WorkFloatType leg_deriv_prev = cnil;

    for (int l = 0; l < max_l; l++)
    {
      leg_val[l + 1] = RecurCoef1[l] * zz * leg_val[l] - l * leg_val_prev;
      leg_val[l + 1] *= RecurCoef2[l];

      leg_deriv[l + 1] = RecurCoef1[l] * (zz * leg_deriv[l] + leg_val[l]) - l * leg_deriv_prev;
      leg_deriv[l + 1] *= RecurCoef2[l];

      leg_val_prev  = leg_val[l];
      leg_deriv_prev = leg_deriv[l];
    }

    for (int l = 0; l < nonlocal_channel_total; l++)
    {

      potential_prefactor[j] += knot_weights_m[j] * radial_pot[l] * leg_val[channel_angmom_m[l]];
      potential_deriv_prefactor[j] += knot_weights_m[j] * radial_pot_grad[l] * leg_val[channel_angmom_m[l]];
      leg_deriv_prefactor[j] += knot_weights_m[j] * radial_pot[l] * leg_deriv[channel_angmom_m[l]] * cos_gradient[j];
    }
  }


  for (int j = 0; j < angular_sample_total; j++)
    for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
      wfn_grad[orbital_index] += potential_prefactor[j] * (orbital_ion_grad_mat[j][orbital_index]);

  if (iat == source_atom_index)
  {
    for (int j = 0; j < angular_sample_total; j++)
      for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
      {
        radial_dot_grad_mat[j][orbital_index] = dot(knot_gradient_table[j][orbital_index], SpatialDeriv(rot_knot_grid_m[j]));
        wfn_grad_mat[j][orbital_index]      = knot_gradient_table[j][orbital_index] - dr * (radial_dot_grad_mat[j][orbital_index] * inv_radius);
        pot_grad[orbital_index] += potential_deriv_prefactor[j] * orb_val_mat[j][orbital_index];
        leg_grad[orbital_index] += leg_deriv_prefactor[j] * orb_val_mat[j][orbital_index];
        wfn_grad[orbital_index] += potential_prefactor[j] * (wfn_grad_mat[j][orbital_index]);
      }
  }
  for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
      dB[cart_axis][sid][groupElecIndex][orbital_index] += WorkFloatType(-1.0) * pot_grad[orbital_index][cart_axis] - leg_grad[orbital_index][cart_axis] + wfn_grad[orbital_index][cart_axis];
}

void PseudoCoreComponent::rotateKnotGrid(const SpatialTensor& real_attr_table)
{
  for (int i = 0; i < sphere_xyz_m.size(); i++)
    if (grid_rotation_flag_)
      rot_knot_grid_m[i] = dot(real_attr_table, sphere_xyz_m[i]);
    else
      rot_knot_grid_m[i] = sphere_xyz_m[i];
}

PseudoCoreComponent::WorkFloatType PseudoCoreComponent::sumKnotPotentials(std::vector<WorkFloatType>& knot_potentials,
                                                                        bool use_tmove_dla) const
{
  WorkFloatType pair_energy(0);
  for (int j = 0; j < angular_sample_total; j++)
  {
    const WorkFloatType knot_ratio_pot = knot_potentials_[j] * std::real(psi_ratio_nonfermion[j]);
    if (use_tmove_dla && knot_ratio_pot > 0)
      knot_potentials[j] *= std::real(psi_ratio_fermion[j]);
    else
      knot_potentials[j] = knot_ratio_pot;
    pair_energy += knot_potentials[j];
  }

  return pair_energy;
}

void PseudoCoreComponent::appendTmoveKnotData(int iel, std::vector<TmoveRecord>& Txy) const
{
  for (int j = 0; j < angular_sample_total; j++)
    Txy.push_back(TmoveRecord(iel, knot_potentials_[j], quad_displacement_[j]));
}

}
