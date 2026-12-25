

#include "SpatialSets/Distances/SeparationTable.h"
#include "SpinOrbitComponent.h"
#include "MathKernels/Angular/Ylm.h"
#include "CPU/BLAS.hpp"
#include "MCHamiltonians/IonPairJob.h"
#include <numeric>

namespace simlib
{
namespace
{
using ComplexNum    = MCTraits::ComplexNum;
using WorkFloatType = MCTraits::WorkFloatType;

int equalityIndicator(int x, int y) { return (!((x == y)) ? (0) : (1)); }

ComplexNum pauliSpinElement(WorkFloatType s1, WorkFloatType s2, int dim)
{
  switch (dim)
  {
  case 0:
    return ComplexNum(std::cos(s1 + s2), 0.0);
  case 1:
    return ComplexNum(std::sin(s1 + s2), 0.0);
  case 2:
    return ComplexNum(0.0, std::sin(s1 - s2));
  default:
    RUN_ABORT("SpinOrbitComponent::pauliSpinElement invalid operator dimension\n");
    return 0;
  }
}

ComplexNum angularMomentumElement(int l, int m1, int m2, int dim)
{
  ComplexNum val;
  WorkFloatType half_coeff = 0.5;
  WorkFloatType zero    = 0.0;
  switch (dim)
  {
  case 0:
    val = half_coeff *
        ComplexNum(std::sqrt(l * (l + 1) - m2 * (m2 + 1)) * equalityIndicator(m1, m2 + 1) +
                        std::sqrt(l * (l + 1) - m2 * (m2 - 1)) * equalityIndicator(m1, m2 - 1),
                    zero);
    return val;
  case 1:
    val = half_coeff *
        ComplexNum(0.0,
                    std::sqrt(l * (l + 1) - m2 * (m2 - 1)) * equalityIndicator(m1, m2 - 1) -
                        std::sqrt(l * (l + 1) - m2 * (m2 + 1)) * equalityIndicator(m1, m2 + 1));
    return val;
  case 2:
    val = ComplexNum(m2 * equalityIndicator(m1, m2), zero);
    return val;
  default:
    RUN_ABORT("SpinOrbitComponent::lMatrixElements Invalid operator dimension\n");
    return 0;
  }
}

ComplexNum spinChannelElement(int l, int m1, int m2, WorkFloatType spin_component, bool plus = true)
{
  WorkFloatType pm = (!(plus) ? (WorkFloatType(-1)) : (WorkFloatType(1)));
  WorkFloatType mp = -1 * pm;


  ComplexNum lx = angularMomentumElement(l, m1, m2, 0);
  ComplexNum ly = angularMomentumElement(l, m1, m2, 1);
  ComplexNum lz = angularMomentumElement(l, m1, m2, 2);

  WorkFloatType cos_twice = std::cos(2 * spin_component);
  WorkFloatType sin_twice = std::sin(2 * spin_component);
  ComplexNum wave_angle(cos_twice, mp * sin_twice);
  ComplexNum eye(0, 1);
  WorkFloatType half_coeff = 0.5;
  ComplexNum val  = half_coeff * (pm * lz + wave_angle * (lx + pm * eye * ly));
  return val;
}

WorkFloatType jobElectronSpin(const ParticleSystem& P, const IonPairJob<WorkFloatType>& job)
{
  return P.spin_moves[job.electron_slot];
}
} // namespace

SpinOrbitComponent::SpinOrbitComponent() : max_l_(0), num_channels_(0), num_ang_nodes_(0), num_spin_nodes_(0), total_nodes_(0), max_radius_(-1) {}

SpinOrbitComponent::~SpinOrbitComponent()
{
  for (int i = 0; i < splines_m_.size(); i++)
    delete splines_m_[i];
}

SpinOrbitComponent* SpinOrbitComponent::makeReplica(const ParticleSystem& qp) const
{
  SpinOrbitComponent* copied_instance = new SpinOrbitComponent(*this);
  for (int i = 0; i < splines_m_.size(); i++)
    copied_instance->splines_m_[i] = splines_m_[i]->makeReplica();
  return copied_instance;
}

void SpinOrbitComponent::print(std::ostream& os) {}

void SpinOrbitComponent::add(int l, RadialSplinePotential* pp)
{
  channel_l_m_.push_back(l);
  splines_m_.push_back(pp);
}

void SpinOrbitComponent::resize_work_arrays(int n, int m, int s)
{
  radial_vals_.resize(m);
  rotated_sphere_grid_m_.resize(n);
  num_channels_ = splines_m_.size();
  num_ang_nodes_    = sphere_grid_xyz_m_.size();
  num_spin_nodes_    = s;
  if (num_spin_nodes_ % 2 != 0 && num_spin_nodes_ > 0)
    throw std::runtime_error("Spin integration uses Simpson's rule. Must have even number of knots in this case");

  total_nodes_ = num_ang_nodes_ * (num_spin_nodes_ + 1);
  wf_ratios_.resize(total_nodes_);
  quad_displacement_.resize(total_nodes_);
  spin_steps_.resize(total_nodes_);
  spin_weights_.resize(total_nodes_);
  auto& up_factors = spin_factor_pair_.first;
  auto& down_factors = spin_factor_pair_.second;
  up_factors.resize(total_nodes_);
  down_factors.resize(total_nodes_);
  if (m != num_channels_)
  {
    RUN_ABORT("SpinOrbitComponent::resize_work_arrays has incorrect number of radial channels\n");
  }
}

void SpinOrbitComponent::setupSpinSumProjector(WorkFloatType r, const PointVec& dr, WorkFloatType spin_old)
{
#ifdef MC_COMPLEX
  auto& up_factors = spin_factor_pair_.first;
  auto& down_factors = spin_factor_pair_.second;

  for (int ip = 0; ip < num_channels_; ip++)
    radial_vals_[ip] = splines_m_[ip]->evaluateSpline(r);

  for (int iq = 0; iq < num_ang_nodes_; iq++)
  {
    up_factors[iq] = 0.0;
    down_factors[iq] = 0.0;
    for (int il = 0; il < num_channels_; il++)
    {
      int l = il + 1;
      for (int m1 = -l; m1 <= l; m1++)
      {
        ComplexNum Y = sphHarmValue(l, m1, dr);
        for (int m2 = -l; m2 <= l; m2++)
        {
          ComplexNum cY    = std::conj(sphHarmValue(l, m2, rotated_sphere_grid_m_[iq]));
          ComplexNum spin_orb_up = spinChannelElement(l, m1, m2, spin_old, true);
          ComplexNum spin_orb_down = spinChannelElement(l, m1, m2, spin_old, false);
          WorkFloatType solid_angle   = 4.0 * M_PI;
          up_factors[iq] += solid_angle * radial_vals_[il] * Y * cY * spin_orb_up * sphere_grid_weight_m_[iq];
          down_factors[iq] += solid_angle * radial_vals_[il] * Y * cY * spin_orb_down * sphere_grid_weight_m_[iq];
        }
      }
    }
  }
#else
  throw std::runtime_error("SpinOrbitComponent::setupExactSpinIntegration only implemented in complex assemble.");
#endif
}

SpinOrbitComponent::WorkFloatType SpinOrbitComponent::evaluatePairPotential(ParticleSystem& W,
                                                     const NullableRef<ProbeParticleSet> vp,
                                                     int iat,
                                                     TrialWF& Psi,
                                                     int iel,
                                                     WorkFloatType r,
                                                     const PointVec& dr)
{
  WorkFloatType spin_old = W.spin_moves[iel];
  assembleNodeGrid(r, dr, spin_old);

  if (vp)
  {
    ProbeParticleSet& virtual_set(*vp);
    virtual_set.proposeMovesWithSpin(W, iel, quad_displacement_, spin_steps_, true, iat);
    Psi.computeRatios(virtual_set, wf_ratios_);
  }
  else
    for (int iq = 0; iq < total_nodes_; iq++)
    {
      W.proposeSpinMove(iel, quad_displacement_[iq], spin_steps_[iq]);
      wf_ratios_[iq] = Psi.computeRatio(W, iel);
      W.discardMove(iel);
      Psi.clearPhaseDiff();
    }

  return computePairProjection(r, dr, spin_old);
}

SpinOrbitComponent::WorkFloatType SpinOrbitComponent::computePairProjection(WorkFloatType r, const PointVec& dr, WorkFloatType spin_old)
{
#ifdef MC_COMPLEX
  node_terms_.resize(total_nodes_);
  ComplexNum pair_energy;
  for (int iq = 0; iq < total_nodes_; iq++)
  {
    WorkFloatType spin_new = spin_old + spin_steps_[iq];
    ComplexNum channel_sum;
    for (int il = 0; il < num_channels_; il++)
    {
      int l = il + 1;
      ComplexNum angular_sum;
      for (int m1 = -l; m1 <= l; m1++)
      {
        ComplexNum Y = sphHarmValue(l, m1, dr);
        for (int m2 = -l; m2 <= l; m2++)
        {
          ComplexNum orbit_spin;
          for (int id = 0; id < 3; id++)
            orbit_spin += angularMomentumElement(l, m1, m2, id) * pauliSpinElement(spin_old, spin_new, id);
          ComplexNum cY = std::conj(sphHarmValue(l, m2, rotated_sphere_grid_m_[iq % num_ang_nodes_]));
          angular_sum += Y * cY * orbit_spin;
        }
      }
      channel_sum += radial_vals_[il] * angular_sum;
    }
    node_terms_[iq] = wf_ratios_[iq] * channel_sum * spin_weights_[iq];
    pair_energy += node_terms_[iq];
  }
  return std::real(pair_energy);
#else
  throw std::runtime_error("SpinOrbitComponent::computePairProjection only implemented in complex assemble.");
#endif
}

SpinOrbitComponent::WorkFloatType SpinOrbitComponent::evaluateOneSpinSumIntegration(ParticleSystem& W,
                                                                         ProbeParticleSet& vp,
                                                                         const int iat,
                                                                         const TrialWF& psi,
                                                                         const int iel,
                                                                         const WorkFloatType r,
                                                                         const PointVec& dr)
{
  WorkFloatType spin_old = W.spin_moves[iel];

  for (int j = 0; j < num_ang_nodes_; j++)
    quad_displacement_[j] = r * rotated_sphere_grid_m_[j] - dr;
  vp.proposeMoves(W, iel, quad_displacement_, true, iat);

  setupSpinSumProjector(r, dr, spin_old);

  psi.computeSpinorRatios(vp, spin_factor_pair_, wf_ratios_);
  const ComplexNum pair_energy = std::accumulate(wf_ratios_.begin(), wf_ratios_.begin() + num_ang_nodes_, ComplexNum());
  return std::real(pair_energy);
}

void SpinOrbitComponent::batch_evaluatePairPotential(const RefListWithHead<SpinOrbitComponent>& spin_orbit_component_list,
                                    const RefListWithHead<ParticleSystem>& particle_sets,
                                    const RefListWithHead<ProbeParticleSet>& vp_group,
                                    const RefListWithHead<TrialWF>& trial_wf_list,
                                    const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                    std::vector<WorkFloatType>& pair_potentials,
                                    WorkspacePool& resource_bundle)
{
  RefList<const std::vector<PointVec>> pos_deltas_list;
  RefList<const std::vector<WorkFloatType>> spin_deltas_list;
  RefList<std::vector<ValueType>> wf_ratios_list;
  RefListWithHead<const ProbeParticleSet> const_virtual_list(vp_group.getHead());
  pos_deltas_list.reserve(spin_orbit_component_list.size());
  spin_deltas_list.reserve(spin_orbit_component_list.size());
  wf_ratios_list.reserve(spin_orbit_component_list.size());
  const_virtual_list.reserve(vp_group.size());

  for (size_t i = 0; i < spin_orbit_component_list.size(); i++)
  {
    SpinOrbitComponent& axis_coord(spin_orbit_component_list[i]);
    const IonPairJob<WorkFloatType>& job = nlpp_job_list[i];
    const WorkFloatType spin_old          = jobElectronSpin(particle_sets[i], job);

    axis_coord.assembleNodeGrid(job.pair_dist, job.ion_electron_offset, spin_old);

    const_virtual_list.push_back(vp_group[i]);
    pos_deltas_list.push_back(axis_coord.quad_displacement_);
    spin_deltas_list.push_back(axis_coord.spin_steps_);
    wf_ratios_list.push_back(axis_coord.wf_ratios_);
  }

  WorkspaceTeamLock<ProbeParticleSet> vset_resource_guard(resource_bundle, vp_group);

  ProbeParticleSet::batchProposeMovesWithSpin(vp_group, particle_sets, pos_deltas_list, spin_deltas_list, nlpp_job_list, true);

  TrialWF::batch_computeRatios(trial_wf_list, const_virtual_list, wf_ratios_list);

  for (size_t i = 0; i < particle_sets.size(); i++)
  {
    SpinOrbitComponent& axis_coord(spin_orbit_component_list[i]);
    const IonPairJob<WorkFloatType>& job = nlpp_job_list[i];
    const WorkFloatType spin_old          = jobElectronSpin(particle_sets[i], job);
    pair_potentials[i]                  = axis_coord.computePairProjection(job.pair_dist, job.ion_electron_offset, spin_old);
  }
}

void SpinOrbitComponent::batch_evaluateOneSpinSumIntegration(const RefListWithHead<SpinOrbitComponent>& spin_orbit_component_list,
                                                        const RefListWithHead<ParticleSystem>& particle_sets,
                                                        const RefListWithHead<ProbeParticleSet>& vp_group,
                                                        const RefListWithHead<TrialWF>& trial_wf_list,
                                                        const RefList<const IonPairJob<WorkFloatType>>& nlpp_job_list,
                                                        std::vector<WorkFloatType>& pair_potentials,
                                                        WorkspacePool& resource_bundle)
{
#ifdef MC_COMPLEX
  RefListWithHead<const ProbeParticleSet> const_virtual_list(vp_group.getHead());
  RefList<const std::vector<PointVec>> pos_deltas_list;
  RefList<std::vector<ValueType>> wf_ratios_list;
  RefList<std::pair<ORBITALSet::OrbitalValues, ORBITALSet::OrbitalValues>> spin_factor_pair_list;
  const_virtual_list.reserve(vp_group.size());
  pos_deltas_list.reserve(spin_orbit_component_list.size());
  wf_ratios_list.reserve(spin_orbit_component_list.size());
  spin_factor_pair_list.reserve(spin_orbit_component_list.size());

  for (size_t i = 0; i < spin_orbit_component_list.size(); i++)
  {
    SpinOrbitComponent& axis_coord(spin_orbit_component_list[i]);
    const IonPairJob<WorkFloatType>& job = nlpp_job_list[i];

    for (int j = 0; j < axis_coord.num_ang_nodes_; j++)
      axis_coord.quad_displacement_[j] = job.pair_dist * axis_coord.rotated_sphere_grid_m_[j] - job.ion_electron_offset;
    axis_coord.setupSpinSumProjector(job.pair_dist, job.ion_electron_offset, jobElectronSpin(particle_sets[i], job));

    const_virtual_list.push_back(vp_group[i]);
    pos_deltas_list.push_back(axis_coord.quad_displacement_);
    wf_ratios_list.push_back(axis_coord.wf_ratios_);
    spin_factor_pair_list.push_back(axis_coord.spin_factor_pair_);
  }

  WorkspaceTeamLock<ProbeParticleSet> vset_resource_guard(resource_bundle, vp_group);

  ProbeParticleSet::batchProposeMoves(vp_group, particle_sets, pos_deltas_list, nlpp_job_list, true);

  TrialWF::batch_computeSpinorRatios(trial_wf_list, const_virtual_list, spin_factor_pair_list, wf_ratios_list);

  for (size_t i = 0; i < particle_sets.size(); i++)
  {
    const std::vector<ValueType>& node_ratios = wf_ratios_list[i];
    pair_potentials[i] = std::accumulate(node_ratios.begin(), node_ratios.begin() + spin_orbit_component_list[i].num_ang_nodes_,
                                         WorkFloatType(0),
                                         [](WorkFloatType sum, const ValueType& ratio) { return sum + std::real(ratio); });
  }
#else
  throw std::runtime_error("SpinOrbitComponent::batch_evaluateOneSpinSumIntegration only implemented in complex assemble");
#endif
}

SpinOrbitComponent::WorkFloatType SpinOrbitComponent::evaluateValueWithParamDerivs(ParticleSystem& W,
                                                                     const NullableRef<ProbeParticleSet> vp,
                                                                     const IonPairJob<WorkFloatType>& job,
                                                                     TrialWF& Psi,
                                                                     const TunableParamSet& optimizable_params,
                                                                     const Vector<ValueType>& logpsi_param_derivs,
                                                                     Vector<ValueType>& param_deriv_local_op)
{
#ifndef MC_COMPLEX
  throw std::runtime_error("SpinOrbitComponent::evaluateValueWithParamDerivs should not be called in real assemble\n");
#else

  const size_t active_var_count = optimizable_params.optimizable_var_count();
  deriv_ratios_.resize(total_nodes_, active_var_count);
  virtual_dlogpsi_.resize(logpsi_param_derivs.size());

  WorkFloatType spin_old = W.spin_moves[job.electron_slot];
  assembleNodeGrid(job.pair_dist, job.ion_electron_offset, spin_old);

  if (vp)
  {
    std::fill(wf_ratios_.begin(), wf_ratios_.end(), ValueType(1));
    computePairProjection(job.pair_dist, job.ion_electron_offset, spin_old);
    ProbeParticleSet& virtual_set(*vp);
    virtual_set.proposeMovesWithSpin(W, job.electron_slot, quad_displacement_, spin_steps_, true, job.ion_ordinal);
    Psi.computeWeightedDerivRatios(virtual_set, optimizable_params, node_terms_, wf_ratios_, param_deriv_local_op);

    ComplexNum pair_energy(0);
    for (int iq = 0; iq < total_nodes_; iq++)
      pair_energy += node_terms_[iq] * wf_ratios_[iq];
    return std::real(pair_energy);
  }
  else
    for (int iq = 0; iq < total_nodes_; iq++)
    {
      PointVec saved_pos = W.R[job.electron_slot];
      W.proposeSpinMove(job.electron_slot, quad_displacement_[iq], spin_steps_[iq]);
      wf_ratios_[iq] = Psi.computeRatio(W, job.electron_slot);
      Psi.commitMove(W, job.electron_slot);
      W.commitMove(job.electron_slot);

      std::fill(virtual_dlogpsi_.begin(), virtual_dlogpsi_.end(), 0.0);
      Psi.collectOptimizerDerivsWF(W, optimizable_params, virtual_dlogpsi_);
      for (int v = 0; v < virtual_dlogpsi_.size(); ++v)
        deriv_ratios_(iq, v) = virtual_dlogpsi_[v] - logpsi_param_derivs[v];

      W.proposeSpinMove(job.electron_slot, -quad_displacement_[iq], -spin_steps_[iq]);
      Psi.computeRatio(W, job.electron_slot);
      Psi.commitMove(W, job.electron_slot);
      W.commitMove(job.electron_slot);
    }

  ComplexNum pair_energy = computePairProjection(job.pair_dist, job.ion_electron_offset, spin_old);
  BLAS::mat_vec_mul('N', active_var_count, total_nodes_, 1.0, deriv_ratios_.data(), active_var_count, node_terms_.data(), 1, 1.0, param_deriv_local_op.data(), 1);

  return std::real(pair_energy);
#endif
}

SpinOrbitComponent::WorkFloatType SpinOrbitComponent::evaluateValueAndDerivativesSpinSumIntegration(
    ParticleSystem& W,
    ProbeParticleSet& vp,
    int iat,
    TrialWF& Psi,
    int iel,
    WorkFloatType r,
    const PointVec& dr,
    const TunableParamSet& optimizable_params,
    const Vector<ValueType>& logpsi_param_derivs,
    Vector<ValueType>& param_deriv_local_op)
{
#ifndef MC_COMPLEX
  throw std::runtime_error("SpinOrbitComponent::evaluateValueWithParamDerivs should not be called in real assemble\n");
#else
  WorkFloatType spin_old = W.spin_moves[iel];
  for (int j = 0; j < num_ang_nodes_; j++)
    quad_displacement_[j] = r * rotated_sphere_grid_m_[j] - dr;
  vp.proposeMoves(W, iel, quad_displacement_, true, iat);
  setupSpinSumProjector(r, dr, spin_old);
  Psi.computeWeightedSpinorDerivRatios(vp, spin_factor_pair_, optimizable_params, wf_ratios_, param_deriv_local_op);

  ComplexNum pair_energy;
  for (size_t iq = 0; iq < num_ang_nodes_; iq++)
    pair_energy += wf_ratios_[iq];
  return std::real(pair_energy);
#endif
}

void SpinOrbitComponent::assembleNodeGrid(const WorkFloatType r, const PointVec& dr, const WorkFloatType spin_old)
{
  int count = 0;
  WorkFloatType spin_min(0.0);
  WorkFloatType index_upper_bound(TWO_PI_RAD);
  WorkFloatType dS = (index_upper_bound - spin_min) / num_spin_nodes_;


  auto appendSpinSliceNodes = [&](const int is, const WorkFloatType r, const PointVec& dr, const WorkFloatType ds,
                                  const WorkFloatType simpson_weight) {
    for (int iq = 0; iq < num_ang_nodes_; iq++)
    {
      int offset      = is * num_ang_nodes_ + iq;
      quad_displacement_[offset] = r * rotated_sphere_grid_m_[iq] - dr;
      spin_steps_[offset] = ds;
      spin_weights_[offset] = 2.0 * simpson_weight * sphere_grid_weight_m_[iq];
      count++;
    }
  };


  for (int is = 1; is <= num_spin_nodes_ - 1; is += 2)
  {
    WorkFloatType spin_new = spin_min + is * dS;
    appendSpinSliceNodes(is, r, dr, spin_new - spin_old, WorkFloatType(4. / 3.) * dS);
  }

  for (int is = 2; is <= num_spin_nodes_ - 2; is += 2)
  {
    WorkFloatType spin_new = spin_min + is * dS;
    appendSpinSliceNodes(is, r, dr, spin_new - spin_old, WorkFloatType(2. / 3.) * dS);
  }

  appendSpinSliceNodes(0, r, dr, spin_min - spin_old, WorkFloatType(1. / 3.) * dS);
  appendSpinSliceNodes(num_spin_nodes_, r, dr, index_upper_bound - spin_old, WorkFloatType(1. / 3.) * dS);

  assert(count == total_nodes_);

  for (int ip = 0; ip < num_channels_; ip++)
    radial_vals_[ip] = splines_m_[ip]->evaluateSpline(r);
}

void SpinOrbitComponent::rotateKnotGrid(const SpatialTensor& real_attr_table)
{
  for (int i = 0; i < sphere_grid_xyz_m_.size(); i++)
    rotated_sphere_grid_m_[i] = dot(real_attr_table, sphere_grid_xyz_m_[i]);
}

}
