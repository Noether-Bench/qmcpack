
#include "SpinMixOrbitalSet.h"
#include "MiscTools/WorkspacePool.h"
#include "Backends/OmpDevice/DeviceIntrinsics.hpp"
#include "CPU/VECTORIZED/inner_product.hpp"

namespace simlib
{
namespace
{
using SpinorValue = SpinMixOrbitalSet::ValueType;

std::pair<SpinorValue, SpinorValue> spinor_phase_factors(ParticleSystem::ScalarReal s)
{
  const SpinMixOrbitalSet::WorkFloatType spin_cos = std::cos(s);
  const SpinMixOrbitalSet::WorkFloatType spin_sin = std::sin(s);
  return {SpinorValue(spin_cos, spin_sin), SpinorValue(spin_cos, -spin_sin)};
}

template<int NUM_PLANES, typename VT, typename RT>
void mix_spinor_vdl_on_device(const RT* spin_angles_ptr,
                              const VT* up_orbital_vdl_ptr,
                              const VT* down_orbital_vdl_ptr,
                              VT* orbital_vdl_ptr,
                              const size_t nw,
                              const size_t requested_orbitals)
{
  #pragma omp target teams distribute map(to:spin_angles_ptr[0:nw])
  for (int iw = 0; iw < nw; iw++)
  {
    RT c, s;
    device_math::sincos(spin_angles_ptr[iw], &s, &c);
    VT eis(c, s), conj_phase(c, -s);
    #pragma omp parallel for collapse(2)
    for (int cart_axis = 0; cart_axis < NUM_PLANES; cart_axis++)
      for (int orbital_index = 0; orbital_index < requested_orbitals; orbital_index++)
      {
        auto offset         = cart_axis * nw * requested_orbitals + iw * requested_orbitals + orbital_index;
        orbital_vdl_ptr[offset] = eis * up_orbital_vdl_ptr[offset] + conj_phase * down_orbital_vdl_ptr[offset];
      }
  }
}
} // namespace

struct SpinMixOrbitalSet::SpinMixOrbitalSetBatchResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<SpinMixOrbitalSetBatchResource>(*this); }
  SpinMixOrbitalSetBatchResource() : ReusableObject("SpinMixOrbitalSet") {}
  SpinMixOrbitalSetBatchResource(const SpinMixOrbitalSetBatchResource&) : SpinMixOrbitalSetBatchResource() {}
  OffloadBatchVDLArray up_orbital_vdl, down_orbital_vdl;
  std::vector<ValueType> up_det_ratios, down_det_ratios;
  std::vector<SpatialDeriv> up_gradients, down_gradients;
  std::vector<WorkFloatType> spin_moves;
};

SpinMixOrbitalSet::SpinMixOrbitalSet(const std::string& buffer_label, std::unique_ptr<ORBITALSet>&& up, std::unique_ptr<ORBITALSet>&& dn)
    : ORBITALSet(buffer_label, up->size()), orbital_up(std::move(up)), orbital_down(std::move(dn))
{
  if (orbital_up->size() != orbital_down->size())
    throw std::runtime_error("SpinMixOrbitalSet::SpinMixOrbitalSet(...):  up and down SPO terms have different sizes.");
}

SpinMixOrbitalSet::~SpinMixOrbitalSet() = default;

std::unique_ptr<ORBITALSet> SpinMixOrbitalSet::makeReplica() const
{
  auto copied_instance = std::make_unique<SpinMixOrbitalSet>(estimator_name_, orbital_up->makeReplica(), orbital_down->makeReplica());
  return copied_instance;
}

void SpinMixOrbitalSet::registerResources(WorkspacePool& resource_bundle) const
{
  orbital_up->registerResources(resource_bundle);
  orbital_down->registerResources(resource_bundle);
  auto index = resource_bundle.registerWorkspace(std::make_unique<SpinMixOrbitalSetBatchResource>());
}

void SpinMixOrbitalSet::borrowResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  auto [up_orbital_list, down_orbital_list] = splitBySpinComponent(orbital_list);
  auto& orbital_head                = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  auto& up_orbital_head             = up_orbital_list.getHead();
  auto& down_orbital_head             = down_orbital_list.getHead();
  up_orbital_head.borrowResource(resource_bundle, up_orbital_list);
  down_orbital_head.borrowResource(resource_bundle, down_orbital_list);
  orbital_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<SpinMixOrbitalSetBatchResource>();
}

void SpinMixOrbitalSet::returnResource(WorkspacePool& resource_bundle, const RefListWithHead<ORBITALSet>& orbital_list) const
{
  auto [up_orbital_list, down_orbital_list] = splitBySpinComponent(orbital_list);
  auto& orbital_head                = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  auto& up_orbital_head             = up_orbital_list.getHead();
  auto& down_orbital_head             = down_orbital_list.getHead();
  up_orbital_head.returnResource(resource_bundle, up_orbital_list);
  down_orbital_head.returnResource(resource_bundle, down_orbital_list);
  resource_bundle.returnWorkspace(orbital_head.batch_scratch_handle_);
}

void SpinMixOrbitalSet::evaluateValuesOnly(const ParticleSystem& P, int iat, OrbitalValues& psi)
{
  const size_t requested_orbitals = psi.size();
  value_scratch_up.resize(requested_orbitals);
  value_scratch_down.resize(requested_orbitals);
  value_scratch_up   = 0.0;
  value_scratch_down = 0.0;

  orbital_up->evaluateValuesOnly(P, iat, value_scratch_up);
  orbital_down->evaluateValuesOnly(P, iat, value_scratch_down);

  ParticleSystem::ScalarReal s = P.effectiveSpin(iat);

  WorkFloatType spin_cos(0.0), spin_sin(0.0);

  spin_cos = std::cos(s);
  spin_sin = std::sin(s);

  ValueType eis(spin_cos, spin_sin);
  ValueType conj_phase(spin_cos, -spin_sin);

  psi = eis * value_scratch_up + conj_phase * value_scratch_down;
}

void SpinMixOrbitalSet::computeDetRatios(const ProbeParticleSet& VP,
                                  OrbitalValues& psi,
                                  const OrbitalValues& inverse_vec,
                                  std::vector<ValueType>& ratio_values)
{
  assert(psi.size() == inverse_vec.size());
  const size_t requested_orbitals = psi.size();
  value_scratch_up.resize(requested_orbitals);
  value_scratch_down.resize(requested_orbitals);

  std::vector<ValueType> up_virtual_ratios(VP.particleCount());
  std::vector<ValueType> down_virtual_ratios(VP.particleCount());
  orbital_up->computeDetRatios(VP, value_scratch_up, inverse_vec, up_virtual_ratios);
  orbital_down->computeDetRatios(VP, value_scratch_down, inverse_vec, down_virtual_ratios);
  for (size_t iat = 0.0; iat < VP.particleCount(); iat++)
  {
    ParticleSystem::ScalarReal s = VP.effectiveSpin(iat);
    WorkFloatType spin_cos           = std::cos(s);
    WorkFloatType spin_sin           = std::sin(s);

    ValueType eis(spin_cos, spin_sin);
    ValueType conj_phase(spin_cos, -spin_sin);

    ratio_values[iat] = eis * up_virtual_ratios[iat] + conj_phase * down_virtual_ratios[iat];
  }
}

void SpinMixOrbitalSet::evaluateComponentDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                                   const RefListWithHead<const ProbeParticleSet>& vp_group,
                                                   const RefList<OrbitalValues>& trial_wf_list,
                                                   const std::vector<const ValueType*>& inverseRowPtrs,
                                                   std::vector<std::vector<ValueType>>& up_virtual_ratio_lists,
                                                   std::vector<std::vector<ValueType>>& down_virtual_ratio_lists) const
{
  auto& orbital_head = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  auto& virtual_particle_head  = vp_group.getHead();
  const size_t nat = virtual_particle_head.particleCount();
  assert(this == &orbital_head);

  const size_t nw                 = orbital_list.size();
  auto [up_orbital_list, down_orbital_list] = splitBySpinComponent(orbital_list);
  auto& up_orbital_head             = up_orbital_list.getHead();
  auto& down_orbital_head             = down_orbital_list.getHead();

  RefList<OrbitalValues> up_value_list, down_value_list;
  for (int iw = 0; iw < nw; iw++)
  {
    auto& spo                   = orbital_list.getDowncastElement<SpinMixOrbitalSet>(iw);
    auto& psi                   = trial_wf_list[iw].get();
    const size_t requested_orbitals = psi.size();

    spo.value_scratch_up.resize(requested_orbitals);
    spo.value_scratch_down.resize(requested_orbitals);

    up_value_list.push_back(spo.value_scratch_up);
    down_value_list.push_back(spo.value_scratch_down);

    std::vector<ValueType> tmp(nat);
    up_virtual_ratio_lists.push_back(tmp);
    down_virtual_ratio_lists.push_back(tmp);
  }

  up_orbital_head.batch_computeDetRatios(up_orbital_list, vp_group, up_value_list, inverseRowPtrs, up_virtual_ratio_lists);
  down_orbital_head.batch_computeDetRatios(down_orbital_list, vp_group, down_value_list, inverseRowPtrs, down_virtual_ratio_lists);
}

void SpinMixOrbitalSet::batch_computeDetRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                     const RefListWithHead<const ProbeParticleSet>& vp_group,
                                     const RefList<OrbitalValues>& trial_wf_list,
                                     const std::vector<const ValueType*>& inverseRowPtrs,
                                     std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  const size_t nw  = orbital_list.size();
  const size_t nat = vp_group.getHead().particleCount();
  std::vector<std::vector<ValueType>> up_virtual_ratio_lists, down_virtual_ratio_lists;
  evaluateComponentDetRatios(orbital_list, vp_group, trial_wf_list, inverseRowPtrs, up_virtual_ratio_lists, down_virtual_ratio_lists);

  for (int iw = 0; iw < nw; iw++)
  {
    const auto& vp             = vp_group[iw];
    const auto& up_component   = up_virtual_ratio_lists[iw];
    const auto& down_component = down_virtual_ratio_lists[iw];
    auto& mixed_ratios         = ratio_vec_list[iw];
    for (size_t iat = 0.0; iat < nat; iat++)
    {
      const auto [eis, conj_phase] = spinor_phase_factors(vp.effectiveSpin(iat));

      mixed_ratios[iat] = eis * up_component[iat] + conj_phase * down_component[iat];
    }
  }
}

void SpinMixOrbitalSet::evaluateDetSpinMixedRatios(const ProbeParticleSet& VP,
                                        OrbitalValues& psi,
                                        const std::pair<OrbitalValues, OrbitalValues>& spin_mult_pair,
                                        const OrbitalValues& inverse_vec,
                                        std::vector<ValueType>& ratio_values)
{
  assert(psi.size() == inverse_vec.size());
  const size_t requested_orbitals = psi.size();
  value_scratch_up.resize(requested_orbitals);
  value_scratch_down.resize(requested_orbitals);

  std::vector<ValueType> up_virtual_ratios(VP.particleCount());
  std::vector<ValueType> down_virtual_ratios(VP.particleCount());
  orbital_up->computeDetRatios(VP, value_scratch_up, inverse_vec, up_virtual_ratios);
  orbital_down->computeDetRatios(VP, value_scratch_down, inverse_vec, down_virtual_ratios);
  for (size_t iat = 0.0; iat < VP.particleCount(); iat++)
  {
    ParticleSystem::ScalarReal s = VP.effectiveSpin(iat);
    WorkFloatType spin_cos           = std::cos(s);
    WorkFloatType spin_sin           = std::sin(s);

    ValueType eis(spin_cos, spin_sin);
    ValueType conj_phase(spin_cos, -spin_sin);

    ratio_values[iat] =
        eis * spin_mult_pair.first[iat] * up_virtual_ratios[iat] + conj_phase * spin_mult_pair.second[iat] * down_virtual_ratios[iat];
  }
}

void SpinMixOrbitalSet::batch_evaluateDetSpinMixedRatios(const RefListWithHead<ORBITALSet>& orbital_list,
                                           const RefListWithHead<const ProbeParticleSet>& vp_group,
                                           const RefList<OrbitalValues>& trial_wf_list,
                                           const RefList<std::pair<OrbitalValues, OrbitalValues>>& spin_factor_pair_list,
                                           const std::vector<const ValueType*>& inverseRowPtrs,
                                           std::vector<std::vector<ValueType>>& ratio_vec_list) const
{
  const size_t nw  = orbital_list.size();
  const size_t nat = vp_group.getHead().particleCount();
  std::vector<std::vector<ValueType>> up_virtual_ratio_lists, down_virtual_ratio_lists;
  evaluateComponentDetRatios(orbital_list, vp_group, trial_wf_list, inverseRowPtrs, up_virtual_ratio_lists, down_virtual_ratio_lists);

  for (int iw = 0; iw < nw; iw++)
  {
    const auto& [up_factors, down_factors] = spin_factor_pair_list[iw].get();
    for (size_t iat = 0.0; iat < nat; iat++)
    {
      const auto [eis, conj_phase] = spinor_phase_factors(vp_group[iw].effectiveSpin(iat));

      ratio_vec_list[iw][iat] = eis * up_factors[iat] * up_virtual_ratio_lists[iw][iat] +
          conj_phase * down_factors[iat] * down_virtual_ratio_lists[iw][iat];
    }
  }
}

void SpinMixOrbitalSet::evaluateVdl(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalGradients& grad_psi, OrbitalValues& laplacian_psi)
{
  const size_t requested_orbitals = psi.size();
  value_scratch_up.resize(requested_orbitals);
  value_scratch_down.resize(requested_orbitals);
  grad_scratch_up.resize(requested_orbitals);
  grad_scratch_down.resize(requested_orbitals);
  laplacian_scratch_up.resize(requested_orbitals);
  laplacian_scratch_down.resize(requested_orbitals);
  value_scratch_up     = 0.0;
  value_scratch_down   = 0.0;
  grad_scratch_up    = 0.0;
  grad_scratch_down  = 0.0;
  laplacian_scratch_up   = 0.0;
  laplacian_scratch_down = 0.0;

  orbital_up->evaluateVdl(P, iat, value_scratch_up, grad_scratch_up, laplacian_scratch_up);
  orbital_down->evaluateVdl(P, iat, value_scratch_down, grad_scratch_down, laplacian_scratch_down);

  ParticleSystem::ScalarReal s = P.effectiveSpin(iat);

  WorkFloatType spin_cos(0.0), spin_sin(0.0);

  spin_cos = std::cos(s);
  spin_sin = std::sin(s);

  ValueType eis(spin_cos, spin_sin);
  ValueType conj_phase(spin_cos, -spin_sin);

  psi   = eis * value_scratch_up + conj_phase * value_scratch_down;
  grad_psi  = eis * grad_scratch_up + conj_phase * grad_scratch_down;
  laplacian_psi = eis * laplacian_scratch_up + conj_phase * laplacian_scratch_down;
}

void SpinMixOrbitalSet::evaluateVDL_spin(const ParticleSystem& P,
                                 int iat,
                                 OrbitalValues& psi,
                                 OrbitalGradients& grad_psi,
                                 OrbitalValues& laplacian_psi,
                                 OrbitalValues& spin_deriv)
{
  const size_t requested_orbitals = psi.size();
  value_scratch_up.resize(requested_orbitals);
  value_scratch_down.resize(requested_orbitals);
  grad_scratch_up.resize(requested_orbitals);
  grad_scratch_down.resize(requested_orbitals);
  laplacian_scratch_up.resize(requested_orbitals);
  laplacian_scratch_down.resize(requested_orbitals);
  value_scratch_up     = 0.0;
  value_scratch_down   = 0.0;
  grad_scratch_up    = 0.0;
  grad_scratch_down  = 0.0;
  laplacian_scratch_up   = 0.0;
  laplacian_scratch_down = 0.0;

  orbital_up->evaluateVdl(P, iat, value_scratch_up, grad_scratch_up, laplacian_scratch_up);
  orbital_down->evaluateVdl(P, iat, value_scratch_down, grad_scratch_down, laplacian_scratch_down);

  ParticleSystem::ScalarReal s = P.effectiveSpin(iat);

  WorkFloatType spin_cos(0.0), spin_sin(0.0);

  spin_cos = std::cos(s);
  spin_sin = std::sin(s);

  ValueType eis(spin_cos, spin_sin);
  ValueType conj_phase(spin_cos, -spin_sin);
  ValueType eye(0, 1.0);

  psi   = eis * value_scratch_up + conj_phase * value_scratch_down;
  grad_psi  = eis * grad_scratch_up + conj_phase * grad_scratch_down;
  laplacian_psi = eis * laplacian_scratch_up + conj_phase * laplacian_scratch_down;
  spin_deriv = eye * (eis * value_scratch_up - conj_phase * value_scratch_down);
}

void SpinMixOrbitalSet::batch_evaluateVdlWithSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                                       const RefListWithHead<ParticleSystem>& particle_list,
                                       int iat,
                                       const RefList<OrbitalValues>& value_vec_list,
                                       const RefList<OrbitalGradients>& psi_gradient_refs,
                                       const RefList<OrbitalValues>& hess_vec_list,
                                       StagedMatrix<ComplexNum>& batch_spin_deriv) const
{
  auto& orbital_head = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  auto& particle_head   = particle_list.getHead();
  assert(this == &orbital_head);

  IndexInteger nw                    = orbital_list.size();
  auto [up_orbital_list, down_orbital_list] = splitBySpinComponent(orbital_list);
  auto& up_orbital_head             = up_orbital_list.getHead();
  auto& down_orbital_head             = down_orbital_list.getHead();

  RefList<OrbitalValues> up_value_list, down_value_list;
  RefList<OrbitalGradients> up_grad_list, down_grad_list;
  RefList<OrbitalValues> up_laplacian_list, down_laplacian_list;
  for (int iw = 0; iw < nw; iw++)
  {
    auto& spo                   = orbital_list.getDowncastElement<SpinMixOrbitalSet>(iw);
    auto& psi                   = value_vec_list[iw].get();
    const size_t requested_orbitals = psi.size();

    spo.value_scratch_up.resize(requested_orbitals);
    spo.value_scratch_down.resize(requested_orbitals);
    spo.grad_scratch_up.resize(requested_orbitals);
    spo.grad_scratch_down.resize(requested_orbitals);
    spo.laplacian_scratch_up.resize(requested_orbitals);
    spo.laplacian_scratch_down.resize(requested_orbitals);

    up_value_list.push_back(spo.value_scratch_up);
    down_value_list.push_back(spo.value_scratch_down);
    up_grad_list.push_back(spo.grad_scratch_up);
    down_grad_list.push_back(spo.grad_scratch_down);
    up_laplacian_list.push_back(spo.laplacian_scratch_up);
    down_laplacian_list.push_back(spo.laplacian_scratch_down);
  }

  up_orbital_head.batch_evaluateVDL(up_orbital_list, particle_list, iat, up_value_list, up_grad_list, up_laplacian_list);
  down_orbital_head.batch_evaluateVDL(down_orbital_list, particle_list, iat, down_value_list, down_grad_list, down_laplacian_list);

  std::vector<std::pair<ValueType, ValueType>> walker_phases(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    walker_phases[iw]            = spinor_phase_factors(particle_list[iw].effectiveSpin(iat));
    const auto [eis, conj_phase] = walker_phases[iw];

    value_vec_list[iw].get()   = eis * up_value_list[iw].get() + conj_phase * down_value_list[iw].get();
    psi_gradient_refs[iw].get()  = eis * up_grad_list[iw].get() + conj_phase * down_grad_list[iw].get();
    hess_vec_list[iw].get() = eis * up_laplacian_list[iw].get() + conj_phase * down_laplacian_list[iw].get();
  }

  const ValueType eye(0, 1.0);
  for (int iw = 0; iw < nw; iw++)
  {
    const auto [eis, conj_phase] = walker_phases[iw];
    for (int orbital_index = 0; orbital_index < batch_spin_deriv.cols(); orbital_index++)
      batch_spin_deriv(iw, orbital_index) = eye * (eis * (up_value_list[iw].get())[orbital_index] - conj_phase * (down_value_list[iw].get())[orbital_index]);
  }
  batch_spin_deriv.syncToDevice();
}

void SpinMixOrbitalSet::batch_evaluateVdlAndRatioGradsSpin(const RefListWithHead<ORBITALSet>& orbital_list,
                                                       const RefListWithHead<ParticleSystem>& particle_list,
                                                       int iat,
                                                       const std::vector<const ValueType*>& inverseRowPtrs,
                                                       OffloadBatchVDLArray& batch_vdl_arr,
                                                       std::vector<ValueType>& ratio_values,
                                                       std::vector<SpatialDeriv>& particle_gradient,
                                                       std::vector<ValueType>& spin_gradient_out) const
{
  auto& orbital_head = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  auto& particle_head   = particle_list.getHead();
  assert(this == &orbital_head);
  assert(batch_vdl_arr.size(0) == DIM_VDL);
  assert(batch_vdl_arr.size(1) == orbital_list.size());
  const size_t nw             = orbital_list.size();
  const size_t requested_orbitals = batch_vdl_arr.size(2);

  auto& batch_resource       = orbital_head.batch_scratch_handle_.fetchResource();
  auto& up_orbital_vdl = batch_resource.up_orbital_vdl;
  auto& down_orbital_vdl = batch_resource.down_orbital_vdl;
  auto& up_det_ratios    = batch_resource.up_det_ratios;
  auto& down_det_ratios    = batch_resource.down_det_ratios;
  auto& up_gradients     = batch_resource.up_gradients;
  auto& down_gradients     = batch_resource.down_gradients;
  auto& spin_moves        = batch_resource.spin_moves;

  up_orbital_vdl.resize(DIM_VDL, nw, requested_orbitals);
  down_orbital_vdl.resize(DIM_VDL, nw, requested_orbitals);
  up_det_ratios.resize(nw);
  down_det_ratios.resize(nw);
  up_gradients.resize(nw);
  down_gradients.resize(nw);
  spin_moves.resize(nw);

  auto [up_orbital_list, down_orbital_list] = splitBySpinComponent(orbital_list);
  auto& up_orbital_head             = up_orbital_list.getHead();
  auto& down_orbital_head             = down_orbital_list.getHead();

  up_orbital_head.batch_evaluateVDLandDetRatioGrads(up_orbital_list, particle_list, iat, inverseRowPtrs, up_orbital_vdl, up_det_ratios,
                                               up_gradients);
  down_orbital_head.batch_evaluateVDLandDetRatioGrads(down_orbital_list, particle_list, iat, inverseRowPtrs, down_orbital_vdl, down_det_ratios,
                                               down_gradients);
  const ValueType eye(0, 1.0);
  for (int iw = 0; iw < nw; iw++)
  {
    ParticleSystem::ScalarReal s = particle_list[iw].effectiveSpin(iat);
    spin_moves[iw]               = s;
    const auto [eis, conj_phase] = spinor_phase_factors(s);

    ratio_values[iw]    = eis * up_det_ratios[iw] + conj_phase * down_det_ratios[iw];
    particle_gradient[iw]     = (eis * up_gradients[iw] * up_det_ratios[iw] + conj_phase * down_gradients[iw] * down_det_ratios[iw]) / ratio_values[iw];
    spin_gradient_out[iw] = eye * (eis * up_det_ratios[iw] - conj_phase * down_det_ratios[iw]) / ratio_values[iw];
  }

  mix_spinor_vdl_on_device<DIM_VDL>(spin_moves.data(), up_orbital_vdl.data(), down_orbital_vdl.data(), batch_vdl_arr.data(), nw,
                                    requested_orbitals);
}

void SpinMixOrbitalSet::evaluate_by_particle(const ParticleSystem& P,
                                     int first,
                                     int last,
                                     OrbitalValueTable& log_slater_value,
                                     OrbitalGradTable& grad_logdet,
                                     OrbitalValueTable& laplacian_logdet)
{
  IndexInteger elec_population = P.particleCount();

  const size_t requested_orbitals = log_slater_value.cols();

  logvalue_scratch_up.resize(elec_population, requested_orbitals);
  logvalue_scratch_down.resize(elec_population, requested_orbitals);

  loggrad_scratch_up.resize(elec_population, requested_orbitals);
  loggrad_scratch_down.resize(elec_population, requested_orbitals);

  loglaplacian_scratch_up.resize(elec_population, requested_orbitals);
  loglaplacian_scratch_down.resize(elec_population, requested_orbitals);

  orbital_up->evaluate_by_particle(P, first, last, logvalue_scratch_up, loggrad_scratch_up, loglaplacian_scratch_up);
  orbital_down->evaluate_by_particle(P, first, last, logvalue_scratch_down, loggrad_scratch_down, loglaplacian_scratch_down);


  for (int iat = first; iat < last; iat++)
  {
    ParticleSystem::ScalarReal s = P.effectiveSpin(iat);

    WorkFloatType spin_cos(0.0), spin_sin(0.0);

    spin_cos = std::cos(s);
    spin_sin = std::sin(s);

    ValueType eis(spin_cos, spin_sin);
    ValueType conj_phase(spin_cos, -spin_sin);

    for (int no = 0; no < requested_orbitals; no++)
    {
      log_slater_value(iat, no)   = eis * logvalue_scratch_up(iat, no) + conj_phase * logvalue_scratch_down(iat, no);
      grad_logdet(iat, no)  = eis * loggrad_scratch_up(iat, no) + conj_phase * loggrad_scratch_down(iat, no);
      laplacian_logdet(iat, no) = eis * loglaplacian_scratch_up(iat, no) + conj_phase * loglaplacian_scratch_down(iat, no);
    }
  }
}

void SpinMixOrbitalSet::batch_evaluate_untransposed(const RefListWithHead<ORBITALSet>& orbital_list,
                                        const RefListWithHead<ParticleSystem>& particle_list,
                                        int first,
                                        int last,
                                        const RefList<OrbitalValueTable>& ln_det_list,
                                        const RefList<OrbitalGradTable>& grad_ln_det_list,
                                        const RefList<OrbitalValueTable>& hess_ln_det_list) const
{
  auto& orbital_head = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  auto& particle_head   = particle_list.getHead();
  assert(this == &orbital_head);

  IndexInteger nw    = orbital_list.size();
  IndexInteger elec_population = particle_head.particleCount();

  auto [up_orbital_list, down_orbital_list] = splitBySpinComponent(orbital_list);
  auto& up_orbital_head             = up_orbital_list.getHead();
  auto& down_orbital_head             = down_orbital_list.getHead();

  struct SpinComponentTables
  {
    std::vector<OrbitalValueTable> value_tables, lapl_tables;
    std::vector<OrbitalGradTable> grad_tables;
    RefList<OrbitalValueTable> value_refs, lapl_refs;
    RefList<OrbitalGradTable> grad_refs;

    void allocate(IndexInteger nw, const OrbitalValueTable& value_shape, const OrbitalGradTable& grad_shape)
    {
      value_tables.reserve(nw);
      grad_tables.reserve(nw);
      lapl_tables.reserve(nw);
      value_refs.reserve(nw);
      grad_refs.reserve(nw);
      lapl_refs.reserve(nw);
      for (int iw = 0; iw < nw; iw++)
      {
        value_tables.emplace_back(value_shape);
        value_refs.emplace_back(value_tables.back());
        grad_tables.emplace_back(grad_shape);
        grad_refs.emplace_back(grad_tables.back());
        lapl_tables.emplace_back(value_shape);
        lapl_refs.emplace_back(lapl_tables.back());
      }
    }
  };

  const size_t requested_orbitals = ln_det_list.front().get().cols();
  OrbitalValueTable scratch_value_matrix(elec_population, requested_orbitals);
  OrbitalGradTable scratch_grad_matrix(elec_population, requested_orbitals);
  SpinComponentTables up_tables, down_tables;
  up_tables.allocate(nw, scratch_value_matrix, scratch_grad_matrix);
  down_tables.allocate(nw, scratch_value_matrix, scratch_grad_matrix);

  up_orbital_head.batch_evaluate_untransposed(up_orbital_list, particle_list, first, last, up_tables.value_refs, up_tables.grad_refs,
                                        up_tables.lapl_refs);
  down_orbital_head.batch_evaluate_untransposed(down_orbital_list, particle_list, first, last, down_tables.value_refs,
                                        down_tables.grad_refs, down_tables.lapl_refs);

  for (int iw = 0; iw < nw; iw++)
  {
    const ParticleSystem& walker_particles = particle_list[iw];
    const OrbitalValueTable& up_value      = up_tables.value_tables[iw];
    const OrbitalValueTable& down_value    = down_tables.value_tables[iw];
    const OrbitalGradTable& up_grad        = up_tables.grad_tables[iw];
    const OrbitalGradTable& down_grad      = down_tables.grad_tables[iw];
    const OrbitalValueTable& up_lapl       = up_tables.lapl_tables[iw];
    const OrbitalValueTable& down_lapl     = down_tables.lapl_tables[iw];
    OrbitalValueTable& mixed_value         = ln_det_list[iw];
    OrbitalGradTable& mixed_grad           = grad_ln_det_list[iw];
    OrbitalValueTable& mixed_lapl          = hess_ln_det_list[iw];
    for (int iat = first; iat < last; iat++)
    {
      const auto [eis, conj_phase] = spinor_phase_factors(walker_particles.effectiveSpin(iat));

      for (int no = 0; no < requested_orbitals; no++)
      {
        mixed_value(iat, no) = eis * up_value(iat, no) + conj_phase * down_value(iat, no);
        mixed_grad(iat, no)  = eis * up_grad(iat, no) + conj_phase * down_grad(iat, no);
        mixed_lapl(iat, no)  = eis * up_lapl(iat, no) + conj_phase * down_lapl(iat, no);
      }
    }
  }
}

void SpinMixOrbitalSet::evaluate_spin_logdet_untransposed(const ParticleSystem& P,
                                          int first,
                                          int last,
                                          OrbitalValueTable& log_slater_value,
                                          OrbitalGradTable& grad_logdet,
                                          OrbitalValueTable& laplacian_logdet,
                                          OrbitalValueTable& spin_deriv_logdet)
{
  IndexInteger elec_population = P.particleCount();

  const size_t requested_orbitals = log_slater_value.cols();
  logvalue_scratch_up.resize(elec_population, requested_orbitals);
  logvalue_scratch_down.resize(elec_population, requested_orbitals);

  loggrad_scratch_up.resize(elec_population, requested_orbitals);
  loggrad_scratch_down.resize(elec_population, requested_orbitals);

  loglaplacian_scratch_up.resize(elec_population, requested_orbitals);
  loglaplacian_scratch_down.resize(elec_population, requested_orbitals);

  orbital_up->evaluate_by_particle(P, first, last, logvalue_scratch_up, loggrad_scratch_up, loglaplacian_scratch_up);
  orbital_down->evaluate_by_particle(P, first, last, logvalue_scratch_down, loggrad_scratch_down, loglaplacian_scratch_down);


  for (int iat = 0; iat < elec_population; iat++)
  {
    ParticleSystem::ScalarReal s = P.effectiveSpin(iat);

    WorkFloatType spin_cos(0.0), spin_sin(0.0);

    spin_cos = std::cos(s);
    spin_sin = std::sin(s);

    ValueType eis(spin_cos, spin_sin);
    ValueType conj_phase(spin_cos, -spin_sin);
    ValueType eye(0, 1.0);

    for (int no = 0; no < requested_orbitals; no++)
    {
      log_slater_value(iat, no)      = eis * logvalue_scratch_up(iat, no) + conj_phase * logvalue_scratch_down(iat, no);
      grad_logdet(iat, no)     = eis * loggrad_scratch_up(iat, no) + conj_phase * loggrad_scratch_down(iat, no);
      laplacian_logdet(iat, no)    = eis * loglaplacian_scratch_up(iat, no) + conj_phase * loglaplacian_scratch_down(iat, no);
      spin_deriv_logdet(iat, no) = eye * (eis * logvalue_scratch_up(iat, no) - conj_phase * logvalue_scratch_down(iat, no));
    }
  }
}

void SpinMixOrbitalSet::snapshotParamsForRotation()
{
  orbital_up->snapshotParamsForRotation();
  orbital_down->snapshotParamsForRotation();
}

void SpinMixOrbitalSet::evaluate_spin_derivative(const ParticleSystem& P, int iat, OrbitalValues& psi, OrbitalValues& grad_psi)
{
  const size_t requested_orbitals = psi.size();
  value_scratch_up.resize(requested_orbitals);
  value_scratch_down.resize(requested_orbitals);
  value_scratch_up   = 0.0;
  value_scratch_down = 0.0;

  orbital_up->evaluateValuesOnly(P, iat, value_scratch_up);
  orbital_down->evaluateValuesOnly(P, iat, value_scratch_down);

  ParticleSystem::ScalarReal s = P.effectiveSpin(iat);

  WorkFloatType spin_cos(0.0), spin_sin(0.0);

  spin_cos = std::cos(s);
  spin_sin = std::sin(s);

  ValueType eis(spin_cos, spin_sin);
  ValueType conj_phase(spin_cos, -spin_sin);
  ValueType eye(0, 1.0);

  psi  = eis * value_scratch_up + conj_phase * value_scratch_down;
  grad_psi = eye * (eis * value_scratch_up - conj_phase * value_scratch_down);
}

void SpinMixOrbitalSet::evaluateSourceDerivatives(const ParticleSystem& P,
                                   int first,
                                   int last,
                                   const ParticleSystem& emitter,
                                   int source_atom_index,
                                   OrbitalGradTable& orbital_grad_vec)
{
  IndexInteger elec_population = P.particleCount();

  const size_t requested_orbitals = orbital_grad_vec.size();
  OrbitalGradTable up_source_gradient(elec_population, requested_orbitals);
  OrbitalGradTable down_source_gradient(elec_population, requested_orbitals);
  orbital_up->evaluateSourceDerivatives(P, first, last, emitter, source_atom_index, up_source_gradient);
  orbital_down->evaluateSourceDerivatives(P, first, last, emitter, source_atom_index, down_source_gradient);

  for (int iat = first; iat < last; iat++)
  {
    ParticleSystem::ScalarReal s = P.effectiveSpin(iat);
    WorkFloatType spin_cos           = std::cos(s);
    WorkFloatType spin_sin           = std::sin(s);
    ValueType eis(spin_cos, spin_sin);
    ValueType conj_phase(spin_cos, -spin_sin);
    for (int imo = 0; imo < requested_orbitals; imo++)
      orbital_grad_vec(iat, imo) = up_source_gradient(iat, imo) * eis + down_source_gradient(iat, imo) * conj_phase;
  }
}

void SpinMixOrbitalSet::rotateOrbitals(const OrbitalValueTable& rot_unitary, bool reuse_saved_copy)
{
  orbital_up->rotateOrbitals(rot_unitary, reuse_saved_copy);
  orbital_down->rotateOrbitals(rot_unitary, reuse_saved_copy);
}

std::pair<RefListWithHead<ORBITALSet>, RefListWithHead<ORBITALSet>> SpinMixOrbitalSet::splitBySpinComponent(
    const RefListWithHead<ORBITALSet>& orbital_list) const
{
  auto& orbital_head      = orbital_list.getDowncastHead<SpinMixOrbitalSet>();
  IndexInteger nw          = orbital_list.size();
  ORBITALSet& up_orbital_head = *(orbital_head.orbital_up);
  ORBITALSet& down_orbital_head = *(orbital_head.orbital_down);
  RefListWithHead<ORBITALSet> up_orbital_list(up_orbital_head);
  RefListWithHead<ORBITALSet> down_orbital_list(down_orbital_head);
  up_orbital_list.reserve(nw);
  down_orbital_list.reserve(nw);
  for (int iw = 0; iw < nw; iw++)
  {
    SpinMixOrbitalSet& spinor_flag = orbital_list.getDowncastElement<SpinMixOrbitalSet>(iw);
    up_orbital_list.emplace_back(*(spinor_flag.orbital_up));
    down_orbital_list.emplace_back(*(spinor_flag.orbital_down));
  }
  return std::make_pair(up_orbital_list, down_orbital_list);
}

}
