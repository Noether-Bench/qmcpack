

#include "KineticEnergyOperator.h"
#include "SpatialSets/ParticleSystem.h"
#include "MCHamiltonians/HamiltonianTerm.h"
#include "KineticLaplacians.h"
#include "MCWaveFunctions/TrialWF.h"
#include "MCDrivers/Population/WalkerSlots.h"
#include "MCWaveFunctions/TrialWFDerivEvaluator.h"
#include "type_traits/CoerceToReal.h"

namespace simlib
{
using WP       = WalkerSlots::SlotIndex;
using Result_t = KineticEnergyOperator::Result_t;

struct KineticEnergyOperator::BatchScratch : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override { return std::make_unique<BatchScratch>(*this); }

  BatchScratch() : ReusableObject("KineticEnergyOperator") {}

  Vector<WorkFloatType> kinetic_samples;
  Vector<std::complex<WorkFloatType>> complex_kinetic_samples;
};

KineticEnergyOperator::KineticEnergyOperator(ParticleSystem& p) : ps_(p)
{
  setEnergyTerm(KINETIC_DOMAIN);
  oneBodyParticleClass(p);
  move_scheme_.set(PARAMETER_DEPENDENT, 1);
  SpeciesRegistry& species_registry(p.speciesRegistry());
  neg_half_inv_masses_.resize(species_registry.size());
  int mass_slot    = species_registry.registerAttribute("mass_unit_set");
  uniform_mass_     = true;
  shared_mass_ = species_registry(mass_slot, 0);
  inv_twice_mass_   = 0.5 / shared_mass_;
  for (int i = 0; i < species_registry.size(); ++i)
  {
    uniform_mass_ &= (std::abs(species_registry(mass_slot, i) - shared_mass_) < 1e-6);
    neg_half_inv_masses_[i] = -1.0 / (2.0 * species_registry(mass_slot, i));
  }
}

KineticEnergyOperator::~KineticEnergyOperator() = default;

void KineticEnergyOperator::buildOneBodyOpMatrix(ParticleSystem& P,
                                                const TrialWFDerivEvaluator& psi,
                                                std::vector<OrbitalValueTable>& B)
{
  ParticleSystem::ParticleDerivVec G;
  ParticleSystem::ParticleSecondDeriv L;

  const IndexInteger elec_population = P.particleCount();
  G.resize(elec_population);
  L.resize(elec_population);

  const IndexInteger group_total = P.species_total();
  assert(B.size() == group_total);
  std::vector<OrbitalValueTable> M;
  std::vector<OrbitalGradTable> slater_grad_M;
  std::vector<OrbitalValueTable> laplacian_M;
  std::vector<OrbitalValueTable> jastrow_grad_cross;
  for (int ig = 0; ig < group_total; ig++)
  {
    const IndexInteger sid    = psi.getTrialWFGroupIndex(ig);
    const IndexInteger orbitals_in_set  = psi.setOrbitalTotal(sid);
    const IndexInteger first  = P.first(ig);
    const IndexInteger last   = P.last(ig);
    const IndexInteger particles_in_group = last - first;
    OrbitalValueTable zero_matrix;
    OrbitalGradTable zero_grad_matrix;

    zero_matrix.resize(particles_in_group, orbitals_in_set);
    zero_grad_matrix.resize(particles_in_group, orbitals_in_set);

    M.push_back(zero_matrix);
    slater_grad_M.push_back(zero_grad_matrix);
    laplacian_M.push_back(zero_matrix);
    jastrow_grad_cross.push_back(zero_matrix);
  }

  psi.collectGradLaplMats(P, M, slater_grad_M, laplacian_M);
  psi.computeJastrowVdl(P, G, L);

  for (int ig = 0; ig < group_total; ig++)
  {
    const IndexInteger sid    = psi.getTrialWFGroupIndex(ig);
    const IndexInteger orbitals_in_set  = psi.setOrbitalTotal(sid);
    const IndexInteger first  = P.first(ig);
    const IndexInteger last   = P.last(ig);
    const IndexInteger particles_in_group = last - first;
    for (int iel = first; iel < last; iel++)
    {
      for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
      {
        jastrow_grad_cross[sid][iel - first][orbital_index] = WorkFloatType(2.0) * dot(SpatialDeriv(G[iel]), slater_grad_M[sid][iel - first][orbital_index]);
        B[sid][iel - first][orbital_index] += WorkFloatType(neg_half_inv_masses_[ig]) *
            (laplacian_M[sid][iel - first][orbital_index] + jastrow_grad_cross[sid][iel - first][orbital_index] +
             ValueType(L[iel] + dot(G[iel], G[iel])) * M[sid][iel - first][orbital_index]);
      }
    }
  }
}

void KineticEnergyOperator::buildOneBodyForceDerivMatrix(ParticleSystem& P,
                                                          ParticleSystem& emitter,
                                                          const TrialWFDerivEvaluator& psi,
                                                          const int iat,
                                                          std::vector<std::vector<OrbitalValueTable>>& force_op_matrices)
{
  const IndexInteger group_total = P.species_total();
  const IndexInteger elec_population   = P.particleCount();

  ParticleSystem::ParticleDerivVec grad_scratch, G;
  ParticleSystem::ParticleSecondDeriv lapl_scratch, L;
  grad_scratch.resize(elec_population);
  G.resize(elec_population);
  lapl_scratch.resize(elec_population);
  L.resize(elec_population);

  std::vector<OrbitalValueTable> M;
  std::vector<OrbitalGradTable> slater_grad_M;
  std::vector<OrbitalValueTable> laplacian_M;

  FixedVector<ParticleSystem::ParticleDerivVec, CORE_DIM> dG;
  FixedVector<ParticleSystem::ParticleSecondDeriv, CORE_DIM> dL;

  for (int dim = 0; dim < CORE_DIM; dim++)
  {
    dG[dim] = grad_scratch;
    dL[dim] = lapl_scratch;
  }

  assert(force_op_matrices.size() == CORE_DIM);
  assert(force_op_matrices[0].size() == group_total);
  std::vector<OrbitalValueTable> value_scratch;
  for (int ig = 0; ig < group_total; ig++)
  {
    const IndexInteger sid    = psi.getTrialWFGroupIndex(ig);
    const IndexInteger orbitals_in_set  = psi.setOrbitalTotal(sid);
    const IndexInteger first  = P.first(ig);
    const IndexInteger last   = P.last(ig);
    const IndexInteger particles_in_group = last - first;

    OrbitalValueTable zero_matrix;
    OrbitalGradTable zero_grad_matrix;

    zero_matrix.resize(particles_in_group, orbitals_in_set);
    zero_grad_matrix.resize(particles_in_group, orbitals_in_set);

    value_scratch.push_back(zero_matrix);
    M.push_back(zero_matrix);
    slater_grad_M.push_back(zero_grad_matrix);
    laplacian_M.push_back(zero_matrix);
  }


  std::vector<std::vector<OrbitalValueTable>> dm, strain_lapl_mats;
  std::vector<std::vector<OrbitalGradTable>> strain_grad_mats;
  dm.push_back(value_scratch);
  dm.push_back(value_scratch);
  dm.push_back(value_scratch);

  strain_lapl_mats.push_back(value_scratch);
  strain_lapl_mats.push_back(value_scratch);
  strain_lapl_mats.push_back(value_scratch);

  strain_grad_mats.push_back(slater_grad_M);
  strain_grad_mats.push_back(slater_grad_M);
  strain_grad_mats.push_back(slater_grad_M);

  psi.collectGradLaplMats(P, M, slater_grad_M, laplacian_M);
  psi.getIonDerivGradLapl(P, emitter, iat, dm, strain_grad_mats, strain_lapl_mats);
  psi.computeJastrowVdl(P, G, L);
  psi.computeJastrowSourceGrad(P, emitter, iat, dG, dL);
  for (int cart_axis = 0; cart_axis < CORE_DIM; cart_axis++)
    for (int ig = 0; ig < group_total; ig++)
    {
      const IndexInteger sid    = psi.getTrialWFGroupIndex(ig);
      const IndexInteger orbitals_in_set  = psi.setOrbitalTotal(sid);
      const IndexInteger first  = P.first(ig);
      const IndexInteger last   = P.last(ig);
      const IndexInteger particles_in_group = last - first;

      for (int iel = first; iel < last; iel++)
      {
        for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
        {
          force_op_matrices[cart_axis][sid][iel - first][orbital_index] = WorkFloatType(neg_half_inv_masses_[ig]) *
              (strain_lapl_mats[cart_axis][sid][iel - first][orbital_index] +
               WorkFloatType(2.0) *
                   (dot(SpatialDeriv(G[iel]), strain_grad_mats[cart_axis][sid][iel - first][orbital_index]) +
                    dot(SpatialDeriv(dG[cart_axis][iel]), slater_grad_M[sid][iel - first][orbital_index])) +
               M[sid][iel - first][orbital_index] * ValueType(dL[cart_axis][iel] + 2.0 * dot(dG[cart_axis][iel], G[iel])) +
               ValueType(L[iel] + dot(G[iel], G[iel])) * dm[cart_axis][sid][iel - first][orbital_index]);
        }
      }
    }
}

void KineticEnergyOperator::buildOneBodyStrainDerivMatrices(ParticleSystem& P,
                                                            const TrialWFDerivEvaluator& psi,
                                                            StrainDerivTables& strain_op_matrices)
{
  const IndexInteger group_total = P.species_total();
  const IndexInteger elec_population   = P.particleCount();

  ParticleSystem::ParticleDerivVec G;
  ParticleSystem::ParticleSecondDeriv L;
  G.resize(elec_population);
  L.resize(elec_population);

  ParticleSystem::ParticleDerivVec dG;
  ParticleSystem::ParticleSecondDeriv dL;
  dG.resize(elec_population);
  dL.resize(elec_population);

  std::vector<OrbitalValueTable> M, laplacian_M;
  std::vector<OrbitalGradTable> slater_grad_M;

  for (int ig = 0; ig < group_total; ig++)
  {
    const IndexInteger sid    = psi.getTrialWFGroupIndex(ig);
    const IndexInteger orbitals_in_set  = psi.setOrbitalTotal(sid);
    const IndexInteger particles_in_group = P.last(ig) - P.first(ig);

    OrbitalValueTable zero_matrix;
    OrbitalGradTable zero_grad_matrix;

    zero_matrix.resize(particles_in_group, orbitals_in_set);
    zero_grad_matrix.resize(particles_in_group, orbitals_in_set);

    M.push_back(zero_matrix);
    slater_grad_M.push_back(zero_grad_matrix);
    laplacian_M.push_back(zero_matrix);
  }

  std::vector<ORBITALSet::StrainScalarMatrices> dM(group_total), strain_lapl_M(group_total);
  std::vector<ORBITALSet::StrainGradientMatrices> strain_grad_M(group_total);
  for (int ig = 0; ig < group_total; ig++)
  {
    const IndexInteger sid    = psi.getTrialWFGroupIndex(ig);
    const IndexInteger orbitals_in_set  = psi.setOrbitalTotal(sid);
    const IndexInteger particles_in_group = P.last(ig) - P.first(ig);
    for (int c = 0; c < CORE_DIM * CORE_DIM; ++c)
    {
      dM[sid][c].resize(particles_in_group, orbitals_in_set);
      strain_lapl_M[sid][c].resize(particles_in_group, orbitals_in_set);
      strain_grad_M[sid][c].resize(particles_in_group, orbitals_in_set);
    }
  }

  psi.collectGradLaplMats(P, M, slater_grad_M, laplacian_M);
  psi.computeJastrowVdl(P, G, L);

  psi.getStrainDerivMatsAll(P, dM, strain_grad_M, strain_lapl_M);

  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
    {
      const int c = mu * CORE_DIM + nu;
      auto& strain_block = strain_op_matrices[c];

      dG = 0.0;
      dL = 0.0;
      ValueType dJ(0.0);
      psi.getStrainJastrowDeriv(P, mu, nu, dJ, dG, dL);

      for (int ig = 0; ig < group_total; ig++)
      {
        const IndexInteger sid   = psi.getTrialWFGroupIndex(ig);
        const IndexInteger orbitals_in_set = psi.setOrbitalTotal(sid);
        const IndexInteger first = P.first(ig);
        const IndexInteger last  = P.last(ig);

        for (int iel = first; iel < last; iel++)
        {
          const int ip = iel - first;

          const ValueType dlapl_term = ValueType(dL[iel] + 2.0 * dot(dG[iel], G[iel]));
          const ValueType lapl_plus_gsq = ValueType(L[iel] + dot(G[iel], G[iel]));

          for (int orbital_index = 0; orbital_index < orbitals_in_set; orbital_index++)
          {
            strain_block[sid][ip][orbital_index] = WorkFloatType(neg_half_inv_masses_[ig]) *
                (strain_lapl_M[sid][c][ip][orbital_index] +
                 WorkFloatType(2.0) *
                     (dot(SpatialDeriv(dG[iel]), slater_grad_M[sid][ip][orbital_index]) +
                      dot(SpatialDeriv(G[iel]), strain_grad_M[sid][c][ip][orbital_index])) +
                 dlapl_term * M[sid][ip][orbital_index] + lapl_plus_gsq * dM[sid][c][ip][orbital_index]);
          }
        }
      }
    }
}

void KineticEnergyOperator::buildOneBodyStrainDerivMatrix(ParticleSystem& P,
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
      comp[ig].resize(strain_op_matrices[ig].rows(), strain_op_matrices[ig].cols());
  }
  buildOneBodyStrainDerivMatrices(P, psi, strain_scratch);
  const auto& component_view = strain_scratch[mu * CORE_DIM + nu];
  for (size_t ig = 0; ig < strain_op_matrices.size(); ++ig)
    strain_op_matrices[ig] = component_view[ig];
}

std::unique_ptr<HamiltonianTerm> KineticEnergyOperator::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{ return std::make_unique<KineticEnergyOperator>(qp); }

void KineticEnergyOperator::registerResources(WorkspacePool& resource_bundle) const
{
  auto fresh_workspace        = std::make_unique<BatchScratch>();
  auto resource_slot = resource_bundle.registerWorkspace(std::move(fresh_workspace));
}

void KineticEnergyOperator::borrowResource(WorkspacePool& resource_bundle,
                                        const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head   = operator_batch.getDowncastHead<KineticEnergyOperator>();
  O_head.batch_scratch_ = resource_bundle.borrowWorkspace<BatchScratch>();
}

void KineticEnergyOperator::returnResource(WorkspacePool& resource_bundle,
                                        const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& O_head = operator_batch.getDowncastHead<KineticEnergyOperator>();
  resource_bundle.returnWorkspace(O_head.batch_scratch_);
}

Result_t KineticEnergyOperator::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
      if (uniform_mass_)
  {
#ifdef MC_COMPLEX
    stored_value_ = std::real(ComplexDot(P.G, P.G) + ComplexSum(P.L));
    stored_value_ *= -inv_twice_mass_;
#else
    stored_value_ = Dot(P.G, P.G) + Sum(P.L);
    stored_value_ *= -inv_twice_mass_;
#endif
  }
  else
  {
    stored_value_ = 0.0;
    for (int i = 0; i < neg_half_inv_masses_.size(); ++i)
    {
      Result_t x = 0.0;
      for (int j = P.first(i); j < P.last(i); ++j)
        x += lap_term(P.G[j], P.L[j]);
      stored_value_ += x * neg_half_inv_masses_[i];
    }
  }
  return stored_value_;
}

bool KineticEnergyOperator::put(xmlNodePtr) { return true; }

bool KineticEnergyOperator::get(std::ostream& os) const
{
  os << "Kinetic energy";
  return true;
}

void KineticEnergyOperator::accumulateIonForceTerms(ParticleSystem& P,
                                          ParticleSystem& ion_pset_ptr,
                                          TrialWF& psi,
                                          ParticleSystem::ParticleCoordList& direct_terms,
                                          ParticleSystem::ParticleCoordList& basis_terms)
{
  using ParticleCoordList       = ParticleSystem::ParticleCoordList;
  using ParticleDerivVec  = ParticleSystem::ParticleDerivVec;
  using ParticleSecondDeriv = ParticleSystem::ParticleSecondDeriv;

  int IonPopulation = ion_pset_ptr.particleCount();
  int NumElec = P.particleCount();

  ParticleSecondDeriv lapl_scaled_(NumElec);
  ParticleDerivVec grad_scaled_(NumElec);

  ParticleDerivVec ion_grad_psi_(IonPopulation), ion_grad_accum_(IonPopulation);
  ParticleCoordList basis_tmp_real_(IonPopulation), ion_grad_psi_real_(IonPopulation);

  FixedVector<ParticleDerivVec, CORE_DIM> ion_grad_of_grad_;
  FixedVector<ParticleSecondDeriv, CORE_DIM> ion_grad_of_lapl_;

  for (int ion_axis = 0; ion_axis < CORE_DIM; ion_axis++)
  {
    ion_grad_of_grad_[ion_axis].resize(NumElec);
    ion_grad_of_lapl_[ion_axis].resize(NumElec);
  }

  ion_grad_psi_     = 0;
  ion_grad_psi_real_ = 0;
  basis_tmp_real_   = 0;
  ion_grad_accum_       = 0;

  WorkFloatType log_amp = psi.computeLogValue(P);
  for (int iat = 0; iat < IonPopulation; iat++)
  {
    for (int ion_axis = 0; ion_axis < CORE_DIM; ion_axis++)
    {
      ion_grad_of_grad_[ion_axis] = 0;
      ion_grad_of_lapl_[ion_axis] = 0;
    }
    ion_grad_psi_[iat] = psi.computeSourceGradient(P, ion_pset_ptr, iat, ion_grad_of_grad_, ion_grad_of_lapl_);
    coerceToReal(ion_grad_psi_[iat], ion_grad_psi_real_[iat]);
    if (uniform_mass_)
    {
      for (int ion_axis = 0; ion_axis < CORE_DIM; ion_axis++)
      {
        lapl_scaled_                 = P.L * ion_grad_psi_[iat][ion_axis];
        grad_scaled_                 = P.G * ion_grad_psi_[iat][ion_axis];
        ion_grad_accum_[iat][ion_axis] = -inv_twice_mass_ *
            (Sum(ion_grad_of_lapl_[ion_axis]) + Sum(lapl_scaled_) + 2.0 * Dot(ion_grad_of_grad_[ion_axis], P.G) + Dot(P.G, grad_scaled_));
      }
    }
    else
    {
      const int mass_groups = neg_half_inv_masses_.size();
      for (int ion_axis = 0; ion_axis < CORE_DIM; ion_axis++)
      {
        const auto& grad_of_grad = ion_grad_of_grad_[ion_axis];
        const auto& grad_of_lapl = ion_grad_of_lapl_[ion_axis];
        for (int g = 0; g < mass_groups; g++)
        {
          const int group_end = P.last(g);
          for (int iel = P.first(g); iel < group_end; iel++)
          {
            ion_grad_accum_[iat][ion_axis] += neg_half_inv_masses_[g] *
                (lap_term_deriv(P.G[iel], grad_of_grad[iel], P.L[iel], grad_of_lapl[iel], ion_grad_psi_[iat][ion_axis]));
          }
        }
      }
    }
    coerceToReal(ion_grad_accum_[iat], basis_tmp_real_[iat]);
  }

  if (uniform_mass_)
  {
    stored_value_ = Dot(P.G, P.G) + Sum(P.L);
    stored_value_ *= -inv_twice_mass_;
  }
  else
  {
    stored_value_ = 0.0;
    for (int i = 0; i < neg_half_inv_masses_.size(); ++i)
    {
      Result_t x = 0.0;
      for (int j = P.first(i); j < P.last(i); ++j)
        x += lap_term(P.G[j], P.L[j]);
      stored_value_ += x * neg_half_inv_masses_[i];
    }
  }

  basis_tmp_real_ -= stored_value_ * ion_grad_psi_real_;
  basis_terms += basis_tmp_real_;
}

void KineticEnergyOperator::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                               const RefListWithHead<TrialWF>& wavefunction_batch,
                                               const RefListWithHead<ParticleSystem>& particle_sets,
                                               const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                               const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const
{
  auto& o_head = operator_batch.getDowncastHead<KineticEnergyOperator>();
  auto& p_head = particle_sets.getHead();
  assert(this == &operator_batch.getHead());

  auto particle_population                        = p_head.particleCount();
  auto& name                                = o_head.tally_label_;
  Vector<WorkFloatType>& kinetic_sample_ref                  = o_head.batch_scratch_.fetchResource().kinetic_samples;
  Vector<std::complex<WorkFloatType>>& complex_kinetic_ref = o_head.batch_scratch_.fetchResource().complex_kinetic_samples;

  auto species_tally = p_head.speciesRegistry().particleCount();
  kinetic_sample_ref.resize(particle_population);
  complex_kinetic_ref.resize(particle_population);
  const WorkFloatType neg_half_inv_mass(-inv_twice_mass_);
  auto evaluateWalkerPerParticle = [particle_population, name, &kinetic_sample_ref, &complex_kinetic_ref,
                                       neg_half_inv_mass](const int walker_slot, const KineticEnergyOperator& bke,
                                                const ParticleSystem& particle_set,
                                                const std::vector<ValueHookVector<WorkFloatType>>& observers) {
    WorkFloatType value = 0;
    std::fill(kinetic_sample_ref.begin(), kinetic_sample_ref.end(), 0.0);
    std::fill(complex_kinetic_ref.begin(), complex_kinetic_ref.end(), 0.0);

    std::complex<WorkFloatType> t1 = 0.0;
    if (bke.uniform_mass_)
      for (int i = 0; i < particle_population; i++)
      {
        t1           = particle_set.L[i] + dot(particle_set.G[i], particle_set.G[i]);
        t1           = neg_half_inv_mass * t1;
        kinetic_sample_ref[i]    = real(t1);
        complex_kinetic_ref[i] = t1;
        value += real(t1);
      }
    else
    {
      for (int s = 0; s < bke.neg_half_inv_masses_.size(); ++s)
      {
        FullReal species_coeff = bke.neg_half_inv_masses_[s];
        for (int i = particle_set.first(s); i < particle_set.last(s); ++i)
        {
          t1 = particle_set.L[i] + dot(particle_set.G[i], particle_set.G[i]);
          t1 *= species_coeff;
          kinetic_sample_ref[i]    = real(t1);
          complex_kinetic_ref[i] = t1;
          value += real(t1);
        }
      }
    }
    for (auto& probe : observers)
    {
      probe.print_report(walker_slot, name, kinetic_sample_ref);
    }
    return value;
  };

  for (int iw = 0; iw < operator_batch.size(); iw++)
  {
    auto& kinetic_operator  = operator_batch.getDowncastElement<KineticEnergyOperator>(iw);
    kinetic_operator.stored_value_ = evaluateWalkerPerParticle(iw, kinetic_operator, particle_sets[iw], observers);
  }
}

void KineticEnergyOperator::batch_evaluatePerParticleWithKinetic(
    const RefListWithHead<HamiltonianTerm>& operator_batch,
    const RefListWithHead<TrialWF>& wavefunction_batch,
    const RefListWithHead<ParticleSystem>& particle_sets,
    const std::vector<ValueHookVector<WorkFloatType>>& observers,
    const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const
{ batch_evaluatePerParticle(operator_batch, wavefunction_batch, particle_sets, observers, ion_observers); }

Result_t KineticEnergyOperator::evaluateReference(ParticleSystem& P)
{
  if (!(uniform_mass_)) {
    stored_value_ = 0.0;
    for (int i = 0; i < neg_half_inv_masses_.size(); ++i)
    {
      Result_t x = 0.0;
      for (int j = P.first(i); j < P.last(i); ++j)
        x += lap_term(P.G[j], P.L[j]);
      stored_value_ += x * neg_half_inv_masses_[i];
    }
  } else {
    stored_value_ = Dot(P.G, P.G) + Sum(P.L);
    stored_value_ *= -inv_twice_mass_;
  }
  return stored_value_;
}

Result_t KineticEnergyOperator::evaluateValueWithParamDerivs(TrialWF& psi,
                                                        ParticleSystem& P,
                                                        const TunableParamSet& optimizable_params,
                                                        const Vector<ValueType>& logpsi_param_derivs,
                                                        Vector<ValueType>& param_deriv_local_op)
{
  psi.collectOptimizerDerivs(P, optimizable_params, const_cast<Vector<ValueType>&>(logpsi_param_derivs), param_deriv_local_op);
  auto& mass_unit_set = P.get_group_masses();
  for (int ig = 0; ig < mass_unit_set.size(); ++ig)
  {
    auto inv_mass = 1.0 / mass_unit_set[ig];
    for (int j = P.first(ig); j < P.last(ig); ++j)
      param_deriv_local_op *= inv_mass;
  }
  return tally_walker_energies(psi, P);
}

void KineticEnergyOperator::batch_evaluateWithParamDerivs(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                            const RefListWithHead<TrialWF>& wavefunction_batch,
                                                            const RefListWithHead<ParticleSystem>& particle_sets,
                                                            const TunableParamSet& optimizable_params,
                                                            const ParamTable<ValueType>& logpsi_param_derivs,
                                                            ParamTable<ValueType>& param_deriv_local_op) const
{
  batch_evaluate(operator_batch, wavefunction_batch, particle_sets);
  TrialWF::batch_computeParameterDerivatives(wavefunction_batch, particle_sets, optimizable_params,
                                                     const_cast<ParamTable<ValueType>&>(logpsi_param_derivs), param_deriv_local_op);

  const int param_tally = logpsi_param_derivs.getNumCols();

  auto& p_head = particle_sets.getHead();
  auto& mass_unit_set     = p_head.get_group_masses();
  for (int iw = 0; iw < wavefunction_batch.size(); iw++)
  {
    Vector<ValueType> param_deriv_view(param_deriv_local_op[iw], param_tally);
    for (int ig = 0; ig < mass_unit_set.size(); ++ig)
    {
      auto inv_mass = 1.0 / mass_unit_set[ig];
      for (int j = p_head.first(ig); j < p_head.last(ig); ++j)
        param_deriv_view *= inv_mass;
    }
  }
}

std::string KineticEnergyOperator::classIdentifier() const { return "KineticEnergyOperator"; }

}
