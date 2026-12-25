
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include <iostream>
#include "MCWaveFunctions/Determinantal/SlaterExpansionBase.h"
#include "MathKernels/InvDetKernels.h"
#include "type_traits/CoerceToReal.h"
#include "MathKernels/DenseMatOps.h"
#include <DeviceLinalg.hpp>
#include "OmpDevice/offloadBLAS.hpp"

namespace simlib
{

struct TrialWFDerivEvaluator::TrialWFDerivEvaluatorMultiWalkerMem : public ReusableObject
{
  using ValueType        = MCTraits::ValueType;
  using PointVec          = MCTraits::PointVec;
  using DevicePosVector = Vector<PointVec, AlignedMappedAllocator<PointVec>>;

  TrialWFDerivEvaluatorMultiWalkerMem();
  TrialWFDerivEvaluatorMultiWalkerMem(const TrialWFDerivEvaluatorMultiWalkerMem&);

  std::unique_ptr<ReusableObject> makeReplica() const override
  { return std::make_unique<TrialWFDerivEvaluatorMultiWalkerMem>(*this); }
  accel_ops::ExecStream<ActiveVendor> queue;
  accel_ops::LinAlgHandle<ActiveVendor> linalg_handle;
};

TrialWFDerivEvaluator::TrialWFDerivEvaluatorMultiWalkerMem::TrialWFDerivEvaluatorMultiWalkerMem()
    : ReusableObject("TrialWFDerivEvaluator"), queue(), linalg_handle(queue)
{}

TrialWFDerivEvaluator::TrialWFDerivEvaluatorMultiWalkerMem::TrialWFDerivEvaluatorMultiWalkerMem(
    const TrialWFDerivEvaluatorMultiWalkerMem& rhs)
    : ReusableObject("TrialWFDerivEvaluator"), queue(), linalg_handle(queue)
{}

void TrialWFDerivEvaluator::registerOrbitalGroup(const ParticleSystem& P, const IndexInteger gid, ORBITALSet* spo)
{
  if (std::find(group_ids_.begin(), group_ids_.end(), gid) == group_ids_.end())
  {
    group_ids_.push_back(gid);
    orbital_sets_.push_back(spo);
  }
}

void TrialWFDerivEvaluator::attachSlaterExpansion(const ParticleSystem& P, const SlaterExpansionBase* msd)
{
  if (slater_expansion_)
  {
    throw std::runtime_error("Error: This TrialWFDerivEvaluator already has a MultiSlaterDet");
  }
  slater_expansion_ = msd;
}

void TrialWFDerivEvaluator::registerResources(WorkspacePool& resource_bundle)
{ resource_bundle.registerWorkspace(std::make_unique<TrialWFDerivEvaluatorMultiWalkerMem>()); }

void TrialWFDerivEvaluator::borrowResource(WorkspacePool& resource_bundle,
                                          const RefListWithHead<TrialWFDerivEvaluator>& wrapper_group)
{
  auto& lead_member          = wrapper_group.getHead();
  lead_member.batch_mem_handle_ = resource_bundle.borrowWorkspace<TrialWFDerivEvaluatorMultiWalkerMem>();
}

void TrialWFDerivEvaluator::returnResource(WorkspacePool& resource_bundle,
                                          const RefListWithHead<TrialWFDerivEvaluator>& wrapper_group)
{
  auto& lead_member = wrapper_group.getHead();

  resource_bundle.returnWorkspace(lead_member.batch_mem_handle_);
}

void TrialWFDerivEvaluator::fillValueMats(const ParticleSystem& P, std::vector<OrbitalValueTable>& value_mats) const
{
  IndexInteger group_total = orbital_sets_.size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger gid    = group_ids_[i];
    const IndexInteger first  = P.first(i);
    const IndexInteger last   = P.last(i);
    const IndexInteger particles_in_group = last - first;
    const IndexInteger orbitals_in_set  = orbital_sets_[i]->getOrbitalExtent();
    OrbitalGradTable tmp_grad_mats;
    OrbitalValueTable tmp_lapl_mats;
    tmp_grad_mats.resize(particles_in_group, orbitals_in_set);
    tmp_lapl_mats.resize(particles_in_group, orbitals_in_set);
    orbital_sets_[i]->evaluate_by_particle(P, first, last, value_mats[i], tmp_grad_mats, tmp_lapl_mats);
  }
}

TrialWFDerivEvaluator::WorkFloatType TrialWFDerivEvaluator::computeJastrowVdl(const ParticleSystem& P,
                                                                      ParticleSystem::ParticleDerivVec& G,
                                                                      ParticleSystem::ParticleSecondDeriv& L) const
{
  PsiPart::LogPsiValue log_amplitude = 0.0;
  G                                      = 0.0;
  L                                      = 0.0;
  for (int i = 0; i < jastrow_comps_.size(); ++i)
  {
    log_amplitude += jastrow_comps_[i]->computeLogValue(P, G, L);
  }
  WorkFloatType directPart = std::real(log_amplitude);
  return directPart;
}

TrialWFDerivEvaluator::WorkFloatType TrialWFDerivEvaluator::computeJastrowRatio(ParticleSystem& P, const int iel) const
{
  int moved_elec_(iel);
  PsiPart::WaveAmplitude r(1.0);
  for (int i = 0; i < jastrow_comps_.size(); ++i)
  {
    r *= jastrow_comps_[i]->ratio(P, moved_elec_);
  }

  WorkFloatType ratio_result(1.0);
  coerceToReal(r, ratio_result);
  return ratio_result;
}

TrialWFDerivEvaluator::WorkFloatType TrialWFDerivEvaluator::evalJastrowRatioAndGrad(ParticleSystem& P,
                                                                        const int iel,
                                                                        SpatialDeriv& per_ion_gradient) const
{
  int moved_elec_(iel);
  PsiPart::WaveAmplitude r(1.0);
  for (int i = 0; i < jastrow_comps_.size(); ++i)
  {
    r *= jastrow_comps_[i]->ratioAndGrad(P, moved_elec_, per_ion_gradient);
  }
  WorkFloatType ratio_result(1.0);
  coerceToReal(r, ratio_result);
  return ratio_result;
}

void TrialWFDerivEvaluator::computeJastrowStrainRatios(const ProbeParticleSet& VP,
                                                           const int mu,
                                                           const int nu,
                                                           std::vector<ValueType>& ratio_values,
                                                           std::vector<ValueType>& deriv_ratios) const
{
  const int nvp = VP.particleCount();

  ratio_values.resize(nvp);
  deriv_ratios.resize(nvp);
  for (int k = 0; k < nvp; ++k)
  {
    ratio_values[k] = ValueType(1.0);
    deriv_ratios[k] = ValueType(0.0);
  }

  std::vector<ValueType> jastrow_ratios(nvp);
  std::vector<ValueType> comp_deriv_ratios(nvp);

  for (int ic = 0; ic < jastrow_comps_.size(); ++ic)
  {
    auto* jastrow_part = jastrow_comps_[ic];
    if (jastrow_part == nullptr)
      continue;

    jastrow_part->fillStrainRatios(VP, mu, nu, jastrow_ratios, comp_deriv_ratios);

    for (int k = 0; k < nvp; ++k)
    {
      const ValueType prev_ratio   = ratio_values[k];
      const ValueType prev_deriv_ratio  = deriv_ratios[k];
      const ValueType comp_ratio  = jastrow_ratios[k];
      const ValueType comp_deriv_ratio = comp_deriv_ratios[k];

      deriv_ratios[k] = prev_deriv_ratio * comp_ratio + prev_ratio * comp_deriv_ratio;
      ratio_values[k]  = prev_ratio * comp_ratio;
    }
  }
}

void TrialWFDerivEvaluator::computeJastrowStrainRatiosAll(
    const ProbeParticleSet& VP,
    std::vector<ValueType>& ratio_values,
    std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM>& deriv_ratios) const
{
  const int nvp = VP.particleCount();

  ratio_values.resize(nvp);
  std::fill(ratio_values.begin(), ratio_values.end(), ValueType(1.0));
  for (auto& d : deriv_ratios)
  {
    d.resize(nvp);
    std::fill(d.begin(), d.end(), ValueType(0.0));
  }

  std::vector<ValueType> jastrow_ratios(nvp);
  std::array<std::vector<ValueType>, CORE_DIM * CORE_DIM> comp_deriv_ratios;
  for (auto& d : comp_deriv_ratios)
    d.resize(nvp);

  for (int ic = 0; ic < jastrow_comps_.size(); ++ic)
  {
    auto* jastrow_part = jastrow_comps_[ic];
    if (jastrow_part == nullptr)
      continue;

    jastrow_part->fillStrainRatiosAll(VP, jastrow_ratios, comp_deriv_ratios);

    for (int k = 0; k < nvp; ++k)
    {
      const ValueType prev_ratio  = ratio_values[k];
      const ValueType comp_ratio = jastrow_ratios[k];

      for (int c = 0; c < CORE_DIM * CORE_DIM; ++c)
        deriv_ratios[c][k] = deriv_ratios[c][k] * comp_ratio + prev_ratio * comp_deriv_ratios[c][k];
      ratio_values[k] = prev_ratio * comp_ratio;
    }
  }
}

void TrialWFDerivEvaluator::collectGradLaplMats(const ParticleSystem& P,
                                         std::vector<OrbitalValueTable>& value_mats,
                                         std::vector<OrbitalGradTable>& grad_mats,
                                         std::vector<OrbitalValueTable>& lapl_mats) const
{
  IndexInteger group_total = value_mats.size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger gid    = group_ids_[i];
    const IndexInteger first  = P.first(i);
    const IndexInteger last   = P.last(i);
    const IndexInteger particles_in_group = last - first;
    const IndexInteger orbitals_in_set  = orbital_sets_[i]->getOrbitalExtent();
    orbital_sets_[i]->evaluate_by_particle(P, first, last, value_mats[i], grad_mats[i], lapl_mats[i]);
  }
}

void TrialWFDerivEvaluator::computeBlockProducts(const std::vector<OrbitalValueTable>& InverseMat,
                                 const std::vector<OrbitalValueTable>& B,
                                 std::vector<OrbitalValueTable>& X)
{
  IndexInteger num_species_held = InverseMat.size();

  for (IndexInteger id = 0; id < num_species_held; id++)
  {
    int species_particle_total = InverseMat[id].rows();
    assert(InverseMat[id].rows() == InverseMat[id].cols());
    OrbitalValueTable tmp_prod_mat;
    X[id].resize(species_particle_total, species_particle_total);
    tmp_prod_mat.resize(species_particle_total, species_particle_total);
    for (int i = 0; i < species_particle_total; i++)
      for (int j = 0; j < species_particle_total; j++)
        for (int k = 0; k < species_particle_total; k++)
        {
          tmp_prod_mat[i][j] += B[id][i][k] * InverseMat[id][k][j];
        }
    for (int i = 0; i < species_particle_total; i++)
      for (int j = 0; j < species_particle_total; j++)
        for (int k = 0; k < species_particle_total; k++)
        {
          X[id][i][j] += InverseMat[id][i][k] * tmp_prod_mat[k][j];
        }
  }
}

void TrialWFDerivEvaluator::applyBlockTransform(const OrbitalValueTable& A, const OrbitalValueTable& B, OrbitalValueTable& X) const
{
  if (X.cols() == 0) return;



  const int num_holes = A.rows();
  const int num_occ   = B.rows();
  const int virt_count  = B.cols();

  assert(A.cols() == num_occ + virt_count);

  for (size_t i = 0; i < num_holes; i++)
    for (size_t j = 0; j < virt_count; j++)
      X(i, j) = A(i, j + num_occ);

  BLAS::mat_mat_mul('n', 'n', virt_count, num_holes, num_occ, -1.0, B.data(), B.cols(), A.data(), A.cols(), 1.0, X.data(), X.cols());
  return;
}

TrialWFDerivEvaluator::IndexInteger TrialWFDerivEvaluator::getTrialWFGroupIndex(const IndexInteger gid) const
{
  IndexInteger found_group(-1);
  for (IndexInteger i = 0; i < group_ids_.size(); i++)
    if (gid == group_ids_[i])
      found_group = i;

  assert(found_group != -1);

  return found_group;
}

std::vector<TrialWFDerivEvaluator::DetExcitationView> TrialWFDerivEvaluator::getSpinBlockViews(
    const ParticleSystem& P,
    std::vector<IndexInteger>& multi_det_orbital_ids) const
{
  auto views = getSlaterExpansion().getSpinBlockViews();
  multi_det_orbital_ids.clear();
  multi_det_orbital_ids.reserve(views.size());
  for (const auto& v : views)
    multi_det_orbital_ids.push_back(getTrialWFGroupIndex(P.getGroupIndex(v.leading_slot)));
  return views;
}

void TrialWFDerivEvaluator::getIonDerivMats(const ParticleSystem& P,
                                      const ParticleSystem& emitter,
                                      const int iat,
                                      std::vector<std::vector<OrbitalValueTable>>& deriv_mats) const
{
  IndexInteger group_total = deriv_mats[0].size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger gid    = group_ids_[i];
    const IndexInteger first  = P.first(i);
    const IndexInteger last   = P.last(i);
    const IndexInteger particles_in_group = last - first;
    const IndexInteger orbitals_in_set  = orbital_sets_[i]->getOrbitalExtent();

    OrbitalGradTable src_grads;

    src_grads.resize(particles_in_group, orbitals_in_set);

    orbital_sets_[i]->evaluateSourceDerivatives(P, first, last, emitter, iat, src_grads);

    for (IndexInteger cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
      for (IndexInteger particle_idx = 0; particle_idx < particles_in_group; particle_idx++)
        for (IndexInteger orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
        {
          deriv_mats[cart_axis][i][particle_idx][orbital_index] += src_grads[particle_idx][orbital_index][cart_axis];
        }
  }
}

void TrialWFDerivEvaluator::getStrainDerivMats(const ParticleSystem& P,
                                         const int mu,
                                         const int nu,
                                         std::vector<OrbitalValueTable>& deriv_mats) const
{
  IndexInteger group_total = deriv_mats.size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger first = P.first(i);
    const IndexInteger last  = P.last(i);

    orbital_sets_[i]->evaluateStrainDeriv(P, first, last, mu, nu, deriv_mats[i]);
  }
}

void TrialWFDerivEvaluator::getStrainDerivMats(const ParticleSystem& P,
                                         const int mu,
                                         const int nu,
                                         std::vector<OrbitalValueTable>& deriv_mats,
                                         std::vector<OrbitalGradTable>& strain_grad_mats,
                                         std::vector<OrbitalValueTable>& deriv_lapl_mats) const
{
  IndexInteger group_total = deriv_mats.size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger first = P.first(i);
    const IndexInteger last  = P.last(i);

    orbital_sets_[i]->evaluateStrainDeriv(P, first, last, mu, nu, deriv_mats[i], strain_grad_mats[i], deriv_lapl_mats[i]);
  }
}

void TrialWFDerivEvaluator::getStrainDerivMatsAll(const ParticleSystem& P,
                                            std::vector<ORBITALSet::StrainScalarMatrices>& deriv_mats,
                                            std::vector<ORBITALSet::StrainGradientMatrices>& strain_grad_mats,
                                            std::vector<ORBITALSet::StrainScalarMatrices>& deriv_lapl_mats) const
{
  IndexInteger group_total = deriv_mats.size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger first = P.first(i);
    const IndexInteger last  = P.last(i);

    orbital_sets_[i]->evaluateStrainDerivAll(P, first, last, deriv_mats[i], strain_grad_mats[i], deriv_lapl_mats[i]);
  }
}

void TrialWFDerivEvaluator::getStrainJastrowDeriv(const ParticleSystem& P,
                                         const int mu,
                                         const int nu,
                                         ValueType& deriv_value,
                                         ParticleSystem::ParticleDerivVec& dG,
                                         ParticleSystem::ParticleSecondDeriv& dL) const
{
  ValueType strain_total = 0.0;
  for (int i = 0; i < jastrow_comps_.size(); ++i)
    strain_total += jastrow_comps_[i]->evalStrainLogDeriv(P, mu, nu, dG, dL);
  deriv_value = strain_total;
}

void TrialWFDerivEvaluator::getIonDerivGradLapl(const ParticleSystem& P,
                                                  const ParticleSystem& emitter,
                                                  int iat,
                                                  std::vector<std::vector<OrbitalValueTable>>& deriv_mats,
                                                  std::vector<std::vector<OrbitalGradTable>>& strain_grad_mats,
                                                  std::vector<std::vector<OrbitalValueTable>>& deriv_lapl_mats) const
{
  IndexInteger group_total = deriv_mats[0].size();
  for (IndexInteger i = 0; i < group_total; i++)
  {
    const IndexInteger gid    = group_ids_[i];
    const IndexInteger first  = P.first(i);
    const IndexInteger last   = P.last(i);
    const IndexInteger particles_in_group = last - first;
    const IndexInteger orbitals_in_set  = orbital_sets_[i]->getOrbitalExtent();

    OrbitalGradTable src_grads;
    SecondDerivMatrix src_hessians;
    OrbitalGradTable src_lapl_grads;

    src_grads.resize(particles_in_group, orbitals_in_set);
    src_hessians.resize(particles_in_group, orbitals_in_set);
    src_lapl_grads.resize(particles_in_group, orbitals_in_set);

    orbital_sets_[i]->evaluateSourceDerivatives(P, first, last, emitter, iat, src_grads, src_hessians, src_lapl_grads);

    for (IndexInteger cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
      for (IndexInteger particle_idx = 0; particle_idx < particles_in_group; particle_idx++)
        for (IndexInteger orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
        {
          deriv_mats[cart_axis][i][particle_idx][orbital_index] += src_grads[particle_idx][orbital_index][cart_axis];
          deriv_lapl_mats[cart_axis][i][particle_idx][orbital_index] += src_lapl_grads[particle_idx][orbital_index][cart_axis];
          for (IndexInteger elec_counter = 0; elec_counter < CORE_DIM; elec_counter++)
            strain_grad_mats[cart_axis][i][particle_idx][orbital_index][elec_counter] += src_hessians[particle_idx][orbital_index](cart_axis, elec_counter);
        }
  }
}

void TrialWFDerivEvaluator::extractSpeciesBlocks(const std::vector<OrbitalValueTable>& A, std::vector<OrbitalValueTable>& SpeciesSlices) const
{
  IndexInteger num_species_held = A.size();
  SpeciesSlices.resize(num_species_held);
  for (IndexInteger id = 0; id < num_species_held; id++)
  {
    IndexInteger species_particle_total = A[id].rows();
    SpeciesSlices[id].resize(species_particle_total, species_particle_total);
    for (IndexInteger i = 0; i < species_particle_total; i++)
      for (IndexInteger j = 0; j < species_particle_total; j++)
        SpeciesSlices[id][i][j] = A[id][i][j];
  }
}

TrialWFDerivEvaluator::SpatialDeriv TrialWFDerivEvaluator::computeJastrowSourceGrad(ParticleSystem& P,
                                                                             ParticleSystem& emitter,
                                                                             const int iat) const
{
  SpatialDeriv single_move_gradient = SpatialDeriv();
  for (int i = 0; i < jastrow_comps_.size(); ++i)
    single_move_gradient += jastrow_comps_[i]->computeSourceGradient(P, emitter, iat);
  return single_move_gradient;
}

TrialWFDerivEvaluator::SpatialDeriv TrialWFDerivEvaluator::computeJastrowSourceGrad(
    ParticleSystem& P,
    ParticleSystem& emitter,
    const int iat,
    FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM>& second_grads,
    FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM>& lapl_per_dim) const
{
  SpatialDeriv single_move_gradient = SpatialDeriv();
  for (int dim = 0; dim < CORE_DIM; dim++)
    for (int i = 0; i < second_grads[0].size(); i++)
    {
      second_grads[dim][i] = SpatialDeriv();
      lapl_per_dim[dim][i] = 0.0;
    }
  for (int i = 0; i < jastrow_comps_.size(); ++i)
    single_move_gradient += jastrow_comps_[i]->computeSourceGradient(P, emitter, iat, second_grads, lapl_per_dim);
  return single_move_gradient;
}

TrialWFDerivEvaluator::ValueType TrialWFDerivEvaluator::computeSpeciesDerivative(const std::vector<OrbitalValueTable>& InverseMat,
                                                                        const std::vector<OrbitalValueTable>& X,
                                                                        const std::vector<OrbitalValueTable>& dM,
                                                                        const std::vector<OrbitalValueTable>& dB) const
{
  IndexInteger num_species_held = InverseMat.size();
  ValueType deriv_value     = 0.0;
  for (int id = 0; id < num_species_held; id++)
  {
    int species_particle_total       = InverseMat[id].rows();
    ValueType dval_species = 0.0;
    for (int i = 0; i < species_particle_total; i++)
      for (int j = 0; j < species_particle_total; j++)
      {
        dval_species += InverseMat[id][i][j] * dB[id][j][i] - X[id][i][j] * dM[id][j][i];
      }
    deriv_value += dval_species;
  }
  return deriv_value;
}

void TrialWFDerivEvaluator::computeExcitationDerivs_obs(const std::vector<OrbitalValueTable>& inv_times_m,
                                                   const std::vector<OrbitalValueTable>& inv_times_b,
                                                   const std::vector<IndexInteger>& multi_det_orbital_ids,
                                                   const std::vector<DetExcitationView>& det_views,
                                                   std::vector<OrbitalValues>& dvals_obs) const
{
  for (size_t view_id = 0; view_id < multi_det_orbital_ids.size(); view_id++)
  {
    IndexInteger sid = multi_det_orbital_ids[view_id];

    const auto& det_view_i = det_views[view_id];

    IndexInteger det_count     = det_view_i.num_determinants;
    size_t elec_population       = det_view_i.particles_per_walker;
    size_t num_occ        = elec_population;
    size_t orbital_total        = det_view_i.orbitals_in_det;
    size_t virt_count       = orbital_total - num_occ;
    size_t virt_start = num_occ;
    assert(orbital_total == setOrbitalTotal(sid));

    if (virt_count == 0)
    {
      assert(det_view_i.excitation_depth == 0);
      dvals_obs[view_id][0] = 0.0;
      continue;
    }











    const auto& inv_m = inv_times_m[sid];
    const auto& inv_b = inv_times_b[sid];

    OrbitalValueTable hole_virt_block(num_occ, virt_count);
    BLAS::mat_mat_mul('n', 'n', virt_count, num_occ, num_occ, -1.0, inv_m.data(), inv_m.cols(), inv_b.data(),
               inv_b.cols(), 0.0, hole_virt_block.data(), hole_virt_block.cols());

    for (size_t i = 0; i < hole_virt_block.rows(); i++)
      for (size_t j = 0; j < hole_virt_block.cols(); j++)
        hole_virt_block(i, j) += inv_b(i, j + virt_start);


    dvals_obs[view_id][0] = 0.0;



    size_t det_base_index  = 1;
    size_t excit_data_base = 1;
    int excitation_depth  = det_view_i.excitation_depth;

    const int* excit_data = det_view_i.det_records;

    auto advance_offsets = [&](size_t excit_level) {
      det_base_index += det_view_i.ndets_per_excit_level[excit_level];
      excit_data_base += det_view_i.ndets_per_excit_level[excit_level] * (3 * excit_level + 1);
    };


    for (size_t k = 1; k <= excitation_depth; k++)
    {
      size_t ndet_at_level = det_view_i.ndets_per_excit_level[k];

      std::vector<IndexInteger> hole_list(k, 0);
      std::vector<IndexInteger> plist(k, 0);

      OrbitalValueTable a(k, k);
      const size_t record_stride = 3 * k + 1;

      for (size_t excit_det_idx = 0; excit_det_idx < ndet_at_level; excit_det_idx++)
      {
        size_t excit_data_offset = excit_data_base + excit_det_idx * record_stride;
        assert(excit_data[excit_data_offset] == k);
        for (size_t i = 0; i < k; i++)
        {
          plist[i] = excit_data[excit_data_offset + k + 1 + i];
          hole_list[i] = excit_data[excit_data_offset + 2 * k + 1 + i];
        }

        for (size_t i = 0; i < k; i++)
          for (size_t j = 0; j < k; j++)
            a(i, j) = inv_m(hole_list[i], plist[j] - virt_start);

        invert_square_matrix(a, false);

        ValueType dval_obs = 0.0;

        for (size_t i = 0; i < k; i++)
          for (size_t j = 0; j < k; j++)
            dval_obs += a(i, j) * hole_virt_block(hole_list[j], plist[i] - virt_start);

        dvals_obs[view_id][det_base_index + excit_det_idx] = dval_obs;
      }

      advance_offsets(k);
    }
  }

  return;
}

void TrialWFDerivEvaluator::computeExcitationDerivs_dparam(const InverseProducts& inv_products,
                                                   const std::vector<IndexInteger>& multi_det_orbital_ids,
                                                   const std::vector<DetExcitationView>& det_views,
                                                   std::vector<OrbitalValues>& dvals_dparam_obs,
                                                   std::vector<OrbitalValues>& dvals_dparam) const
{
  for (size_t view_id = 0; view_id < multi_det_orbital_ids.size(); view_id++)
  {
    IndexInteger sid = multi_det_orbital_ids[view_id];

    const auto& det_view_i = det_views[view_id];

    IndexInteger det_count     = det_view_i.num_determinants;
    size_t elec_population       = det_view_i.particles_per_walker;
    size_t num_occ        = elec_population;
    size_t orbital_total        = det_view_i.orbitals_in_det;
    size_t virt_count       = orbital_total - num_occ;
    size_t virt_start = num_occ;
    assert(orbital_total == setOrbitalTotal(sid));

    if (virt_count == 0)
    {
      assert(det_view_i.excitation_depth == 0);
      dvals_dparam_obs[view_id][0] = 0.0;
      dvals_dparam[view_id][0]   = 0.0;
      continue;
    }










    OrbitalValueTable dm_b_prod(num_occ, orbital_total);
    BLAS::mat_mat_mul('n', 'n', orbital_total, num_occ, num_occ, 1.0, inv_products.dm[sid].data(), inv_products.dm[sid].cols(), inv_products.b[sid].data(),
               inv_products.b[sid].cols(), 0.0, dm_b_prod.data(), dm_b_prod.cols());


    OrbitalValueTable db_minus_prod(num_occ, orbital_total);
    db_minus_prod = inv_products.db[sid] - dm_b_prod;

    OrbitalValueTable db_minus_prod_hv(num_occ, virt_count);
    applyBlockTransform(db_minus_prod, inv_products.m[sid], db_minus_prod_hv);

    OrbitalValueTable dm_mv_hv(num_occ, virt_count);
    applyBlockTransform(inv_products.dm[sid], inv_products.m[sid], dm_mv_hv);

    OrbitalValueTable b_mv_ov(num_occ, virt_count);
    applyBlockTransform(inv_products.b[sid], inv_products.m[sid], b_mv_ov);

    BLAS::mat_mat_mul('n', 'n', virt_count, num_occ, num_occ, -1.0, b_mv_ov.data(), b_mv_ov.cols(), inv_products.dm[sid].data(),
               inv_products.dm[sid].cols(), 1.0, db_minus_prod_hv.data(), db_minus_prod_hv.cols());


    dvals_dparam_obs[view_id][0] = 0.0;
    dvals_dparam[view_id][0]   = 0.0;




    size_t det_base_index  = 1;
    size_t excit_data_base = 1;
    int excitation_depth  = det_view_i.excitation_depth;

    const int* excit_data = det_view_i.det_records;

    auto advance_offsets = [&](size_t excit_level) {
      det_base_index += det_view_i.ndets_per_excit_level[excit_level];
      excit_data_base += det_view_i.ndets_per_excit_level[excit_level] * (3 * excit_level + 1);
    };


    for (size_t k = 1; k <= excitation_depth; k++)
    {
      size_t ndet_at_level = det_view_i.ndets_per_excit_level[k];

      std::vector<IndexInteger> hole_list(k, 0);
      std::vector<IndexInteger> plist(k, 0);



      OrbitalValueTable a(k, k);
      OrbitalValueTable x2(k, k);
      OrbitalValueTable x3(k, k);
      OrbitalValueTable x4(k, k);

      OrbitalValueTable dm_mv_hv_inv(k, k);
      OrbitalValueTable b_mv_ov_inv(k, k);

      for (size_t excit_det_idx = 0; excit_det_idx < ndet_at_level; excit_det_idx++)
      {
        size_t excit_data_offset = excit_data_base + excit_det_idx * (3 * k + 1);
        assert(excit_data[excit_data_offset] == k);
        for (size_t i = 0; i < k; i++)
        {
          plist[i] = excit_data[excit_data_offset + k + 1 + i];
          hole_list[i] = excit_data[excit_data_offset + 2 * k + 1 + i];
        }

        for (size_t i = 0; i < k; i++)
          for (size_t j = 0; j < k; j++)
          {
            a(i, j)  = inv_products.m[sid](hole_list[i], plist[j] - virt_start);
            x2(i, j) = dm_mv_hv(hole_list[i], plist[j] - virt_start);
            x3(i, j) = b_mv_ov(hole_list[i], plist[j] - virt_start);
            x4(i, j) = db_minus_prod_hv(hole_list[i], plist[j] - virt_start);
          }

        invert_square_matrix(a, false);

        BLAS::mat_mat_mul('n', 'n', k, k, k, 1.0, x3.data(), x3.cols(), a.data(), a.cols(), 0.0, b_mv_ov_inv.data(),
                   b_mv_ov_inv.cols());

        BLAS::mat_mat_mul('n', 'n', k, k, k, 1.0, x2.data(), x2.cols(), a.data(), a.cols(), 0.0, dm_mv_hv_inv.data(),
                   dm_mv_hv_inv.cols());


        ValueType dval_dparam_obs = 0.0;
        ValueType dval_dparam   = 0.0;


        for (size_t i = 0; i < k; i++)
        {
          dval_dparam += dm_mv_hv_inv(i, i);
          for (size_t j = 0; j < k; j++)
          {
            dval_dparam_obs += a(i, j) * x4(j, i) - dm_mv_hv_inv(i, j) * b_mv_ov_inv(j, i);
          }
        }

        dvals_dparam_obs[view_id][det_base_index + excit_det_idx] = dval_dparam_obs;
        dvals_dparam[view_id][det_base_index + excit_det_idx]   = dval_dparam;
      }

      advance_offsets(k);
    }
  }

  return;
}

std::tuple<TrialWFDerivEvaluator::ValueType, TrialWFDerivEvaluator::ValueType, TrialWFDerivEvaluator::ValueType>
    TrialWFDerivEvaluator::computeMultiDetDerivativeTotals(const std::vector<DetExcitationView>& det_views,
                                                    const std::vector<OrbitalValues>& dvals_dparam_obs,
                                                    const std::vector<OrbitalValues>& dvals_obs,
                                                    const std::vector<OrbitalValues>& dvals_dparam) const
{
  const auto& msd                                = getSlaterExpansion();
  const int num_slater_dets                       = msd.countSlaterDets();
  const std::vector<ValueType>& C                = msd.get_expansion_coefs();
  const std::vector<std::vector<size_t>>& coef_to_node = msd.get_coef_to_node();

  const int radial_group_total = static_cast<int>(det_views.size());

  ValueType psi_total   = C[0];
  ValueType total_dparam_obs = 0.0;
  ValueType total_obs     = 0.0;
  ValueType total_dparam   = 0.0;
  ValueType total_obs_dparam  = 0.0;

  for (size_t slater_idx = 1; slater_idx < num_slater_dets; slater_idx++)
  {
    ValueType scratch_orbital_row   = C[slater_idx];
    ValueType tmp_dparam_obs = 0.0;
    ValueType tmp_obs     = 0.0;
    ValueType tmp_dparam   = 0.0;

    for (size_t species_pos = 0; species_pos < radial_group_total; species_pos++)
    {
      size_t group_det_index = coef_to_node[species_pos][slater_idx];

      tmp_dparam_obs += dvals_dparam_obs[species_pos][group_det_index];
      tmp_obs += dvals_obs[species_pos][group_det_index];
      tmp_dparam += dvals_dparam[species_pos][group_det_index];
      scratch_orbital_row *= det_views[species_pos].ref_ratios[group_det_index];
    }

    psi_total += scratch_orbital_row;
    total_dparam_obs += tmp_dparam_obs * scratch_orbital_row;
    total_obs += tmp_obs * scratch_orbital_row;
    total_dparam += tmp_dparam * scratch_orbital_row;
    total_obs_dparam += tmp_obs * tmp_dparam * scratch_orbital_row;
  }

  ValueType norm_dparam_obs = total_dparam_obs / psi_total;
  ValueType norm_obs     = total_obs / psi_total;
  ValueType norm_dparam   = total_dparam / psi_total;
  ValueType norm_obs_dparam  = total_obs_dparam / psi_total;

  ValueType dparam_psi = norm_dparam;

  ValueType ObsPsi = norm_obs;

  ValueType dparam_obs_psi = norm_obs_dparam + norm_dparam_obs - norm_obs * norm_dparam;

  return {dparam_obs_psi, dparam_psi, ObsPsi};
}

void TrialWFDerivEvaluator::assembleIntermediates_dparam(const std::vector<OrbitalValueTable>& InverseMat,
                                                 const std::vector<std::vector<OrbitalValueTable>>& dB,
                                                 const std::vector<std::vector<OrbitalValueTable>>& dM,
                                                 std::vector<std::vector<OrbitalValueTable>>& inv_times_db,
                                                 std::vector<std::vector<OrbitalValueTable>>& inv_times_dm)
{
  IndexInteger num_species_held = InverseMat.size();
  IndexInteger ndim     = dB.size();

  for (IndexInteger id = 0; id < num_species_held; id++)
  {
    int species_particle_total = InverseMat[id].rows();
    assert(InverseMat[id].rows() == InverseMat[id].cols());

    for (IndexInteger cart_axis = 0; cart_axis < ndim; cart_axis++)
    {
      int orbital_total = dM[cart_axis][id].cols();
      BLAS::mat_mat_mul('n', 'n', orbital_total, species_particle_total, species_particle_total, 1.0, dM[cart_axis][id].data(), dM[cart_axis][id].cols(), InverseMat[id].data(),
                 InverseMat[id].cols(), 0.0, inv_times_dm[cart_axis][id].data(), inv_times_dm[cart_axis][id].cols());
      BLAS::mat_mat_mul('n', 'n', orbital_total, species_particle_total, species_particle_total, 1.0, dB[cart_axis][id].data(), dB[cart_axis][id].cols(), InverseMat[id].data(),
                 InverseMat[id].cols(), 0.0, inv_times_db[cart_axis][id].data(), inv_times_db[cart_axis][id].cols());
    }
  }
}

void TrialWFDerivEvaluator::invertSpeciesBlocks(const std::vector<OrbitalValueTable>& M, std::vector<OrbitalValueTable>& InverseMat)
{
  IndexInteger num_species_held = M.size();
  for (IndexInteger id = 0; id < num_species_held; id++)
  {
    assert(M[id].cols() == M[id].rows());
    InverseMat[id] = M[id];
    invert_square_matrix(InverseMat[id]);
  }
}

void TrialWFDerivEvaluator::assembleIntermediates(const std::vector<OrbitalValueTable>& InverseMat,
                                             const std::vector<OrbitalValueTable>& B,
                                             const std::vector<OrbitalValueTable>& M,
                                             std::vector<OrbitalValueTable>& X,
                                             std::vector<OrbitalValueTable>& inv_times_b,
                                             std::vector<OrbitalValueTable>& inv_times_m)
{
  IndexInteger num_species_held = InverseMat.size();

  for (IndexInteger id = 0; id < num_species_held; id++)
  {
    int species_particle_total = InverseMat[id].rows();
    assert(InverseMat[id].rows() == InverseMat[id].cols());
    assert(X[id].rows() == species_particle_total);
    assert(X[id].cols() == species_particle_total);
    int orbital_total  = M[id].cols();
    int virt_count = orbital_total - species_particle_total;


    if (virt_count > 0)
      BLAS::mat_mat_mul('n', 'n', virt_count, species_particle_total, species_particle_total, 1.0, M[id].data() + species_particle_total, M[id].cols(), InverseMat[id].data(),
                 InverseMat[id].cols(), 0.0, inv_times_m[id].data(), inv_times_m[id].cols());

    BLAS::mat_mat_mul('n', 'n', orbital_total, species_particle_total, species_particle_total, 1.0, B[id].data(), B[id].cols(), InverseMat[id].data(), InverseMat[id].cols(), 0.0,
               inv_times_b[id].data(), inv_times_b[id].cols());


    BLAS::mat_mat_mul('n', 'n', species_particle_total, species_particle_total, species_particle_total, 1.0, InverseMat[id].data(), InverseMat[id].cols(), inv_times_b[id].data(),
               inv_times_b[id].cols(), 0.0, X[id].data(), X[id].cols());
  }
}

void TrialWFDerivEvaluator::zeroMatrices(std::vector<OrbitalValueTable>& A)
{
  for (IndexInteger id = 0; id < A.size(); id++)
  {
    A[id] = 0.0;
  }
}

void TrialWFDerivEvaluator::zeroVectors(std::vector<OrbitalValues>& A)
{
  for (IndexInteger id = 0; id < A.size(); id++)
  {
    A[id] = 0.0;
  }
}

TrialWFDerivEvaluator::ValueType TrialWFDerivEvaluator::traceProductSum(const std::vector<OrbitalValueTable>& A,
                                                         const std::vector<OrbitalValueTable>& B)
{
  IndexInteger num_species_held = A.size();
  assert(A.size() == B.size());
  ValueType val = 0.0;
  for (IndexInteger id = 0; id < num_species_held; id++)
  {
    int species_particle_total      = A[id].rows();
    ValueType val_species = 0.0;
    assert(A[id].cols() == B[id].rows() && A[id].rows() == B[id].cols());
    for (int i = 0; i < A[id].rows(); i++)
      for (int j = 0; j < A[id].cols(); j++)
      {
        val_species += A[id][i][j] * B[id][j][i];
      }
    val += val_species;
  }

  return val;
}

TrialWFDerivEvaluator::IndexInteger TrialWFDerivEvaluator::fillElectronRow(const ParticleSystem& P,
                                                            const IndexInteger iel,
                                                            OrbitalValues& val) const
{
  IndexInteger gid = P.getGroupIndex(iel);
  IndexInteger sid = getTrialWFGroupIndex(gid);

  OrbitalGradients temp_grad;
  OrbitalValues temp_lapl;

  IndexInteger orbitals_in_set = orbital_sets_[sid]->getOrbitalExtent();

  temp_grad.resize(orbitals_in_set);
  temp_lapl.resize(orbitals_in_set);

  orbital_sets_[sid]->evaluateVdl(P, iel, val, temp_grad, temp_lapl);

  return sid;
}
}
