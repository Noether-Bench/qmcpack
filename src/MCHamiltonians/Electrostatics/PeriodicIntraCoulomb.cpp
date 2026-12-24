

#include "PeriodicIntraCoulomb.h"
#include <cstdint>
#include <numeric>
#include "EwaldLatticeSum.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "MiscTools/TraceScopeLog.h"
#include <WorkspacePool.h>
#include <Transport/UniformAbortError.h>
#include "MathKernels/Radial/Cubic1DLinearTable.h"
#include "type_traits/RefListWithHead.h"
#include <numeric>

namespace simlib
{
struct PeriodicIntraCoulomb::PeriodicIntraCoulombBatchScratch : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  {
    return std::make_unique<PeriodicIntraCoulombBatchScratch>(*this);
  }

  PeriodicIntraCoulombBatchScratch() : ReusableObject("PeriodicIntraCoulomb") {}

  Vector<PeriodicIntraCoulomb::Result_t, PageLockedMappedAllocator<PeriodicIntraCoulomb::Result_t>> walker_values_offload;

  Vector<WorkFloatType, AlignedMappedAllocator<WorkFloatType>> batch_distances_subset;

  Vector<WorkFloatType> center_values;

  Vector<WorkFloatType> const_energy_pp;
};

PeriodicIntraCoulomb::PeriodicIntraCoulomb(ParticleSystem& ref,
                           bool active,
                           bool with_forces,
                           BackendKind backend,
                           size_t offload_row_block)
    : ForceContribution(ref, ref),
      is_enabled(active),
      NeedsSetup(true),
      constEnergy(0.0),
      ForcesEnabled(with_forces),
      is_planar(PeriodicCoulombSingleton::selected_kind == PeriodicCoulombSingleton::SLAB_LATTICE_SUM),
      Ps(ref),
      offload_enabled_(active && !with_forces && backend == BackendKind::OPENMP_OFFLOAD),
      offload_row_block_(offload_row_block),
      dist_intra_ID(ref.attachDistTable(ref, DistTableMode::NO_MODES)),
      long_range_timer_(allocGlobalTimer("PeriodicIntraCoulomb::FarField", timer_level_detailed)),
      short_range_timer_(allocGlobalTimer("PeriodicIntraCoulomb::ShortRange", timer_level_detailed)),
      offload_stopwatch_(allocGlobalTimer("PeriodicIntraCoulomb::offload", timer_level_detailed))
{
  assert(offload_row_block_ > 0 && "PeriodicIntraCoulomb offload_row_block must be positive.");
  if (offload_enabled_)
    assert(ref.getPosStore().getStoreKind() == PositionStoreKind::POSITION_OFFLOAD);

  ScopeTracer PRE("PeriodicIntraCoulomb", "PeriodicIntraCoulomb");
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(ref);
  ParticleRefName = ref.distanceTableFor(dist_intra_ID).displayName();

  initSplit(ref);

  if (ForcesEnabled)
    refreshSource(ref);

  if (!is_enabled)
    setupPassiveSource(ref);
}

PeriodicIntraCoulomb::~PeriodicIntraCoulomb() = default;

void PeriodicIntraCoulomb::setupPassiveSource(ParticleSystem& ref)
{
  ref.update();
  refreshSource(ref);

  ewaldlatticesum::DimTensor lattice_vectors;
  ewaldlatticesum::PositionList position_array;
  ewaldlatticesum::PointChargeList pair_charges;

  lattice_vectors = Ps.cellLattice().R;

  position_array.resize(CenterTotal);
  pair_charges.resize(CenterTotal);
  for (int i = 0; i < CenterTotal; ++i)
  {
    position_array[i] = Ps.R[i];
    pair_charges[i]  = Zat[i];
  }

  WorkFloatType ewald_ref        = ewaldlatticesum::periodicEnergy(lattice_vectors, position_array, pair_charges);
  WorkFloatType ewald_err_per_atom = std::abs(stored_value_ - ewald_ref) / CenterTotal;
  run_log() << "Checking ion-ion Ewald energy against reference..." << std::endl;
  if (ewald_err_per_atom > Ps.cellLattice().LR_accuracy)
  {
    std::ostringstream msg;
    msg << std::setprecision(14);
    msg << "in ion-ion Ewald energy exceeds " << Ps.cellLattice().LR_accuracy << " Ha/atom tolerance." << std::endl;
    msg << std::endl;
    msg << "  Reference ion-ion energy_unit_set: " << ewald_ref << std::endl;
    msg << "  MCSIM   ion-ion energy_unit_set: " << stored_value_ << std::endl;
    msg << "            ion-ion difference  : " << stored_value_ - ewald_ref << std::endl;
    msg << "            gauss_step/atom     : " << (stored_value_ - ewald_ref) / CenterTotal << std::endl;
    msg << "            tolerance     : " << Ps.cellLattice().LR_accuracy << std::endl;
    msg << std::endl;
    msg << "Please try increasing the product_cutoff parameter in the <periodic_cell/>" << std::endl;
    msg << "input.  Alternatively, the tolerance can be increased by setting the" << std::endl;
    msg << "LR_accuracy parameter in <periodic_cell/> to a value greater than " << Ps.cellLattice().LR_accuracy << ". "
        << std::endl;
    msg << "If you increase the tolerance, please perform careful checks of energy" << std::endl;
    msg << "differences to ensure this error is controlled for your application." << std::endl;
    msg << std::endl;

    throw UniformAbortError(msg.str());
  }
  else
  {
    run_log() << "  Check passed." << std::endl;
  }
}

void PeriodicIntraCoulomb::batch_evaluate(const RefListWithHead<HamiltonianTerm>& operator_batch,
                               const RefListWithHead<ParticleSystem>& particle_sets) const
{
  auto& o_head = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
  auto& p_head = particle_sets.getHead();
  assert(this == &operator_batch.getHead());

  if (!o_head.is_enabled)
    return;

  if (offload_enabled_)
  {

    auto short_results = batch_evalShortRange_offload(operator_batch, particle_sets);

    for (int iw = 0; iw < operator_batch.size(); iw++)
    {
      auto& intra_op  = operator_batch.getDowncastElement<PeriodicIntraCoulomb>(iw);
      intra_op.stored_value_ = intra_op.evalLongRange(particle_sets[iw]) + short_results[iw] + constEnergy;
    }
  }
  else
    TermDependsOnlyOnParticleSet::batch_evaluate(operator_batch, particle_sets);
}

void PeriodicIntraCoulomb::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  registerPropertySlot(plist);
  if (ForcesEnabled)
    appendForceObservables(plist);
}

PeriodicIntraCoulomb::Result_t PeriodicIntraCoulomb::tally_walker_energies(ParticleSystem& P)
{
  if (is_enabled)
  {
      stored_value_ = evalLongRange(P) + evalShortRange(P) + constEnergy;
  }
  return stored_value_;
}

void PeriodicIntraCoulomb::refreshSource(ParticleSystem& s)
{
  s.update();
  fullPrecisionReal eL(0.0), eS(0.0);
  if (ForcesEnabled)
  {
    ion_forces_ = 0.0;
    eS      = evalShortRangeWithForces(s);
    eL      = evalLongRangeWithForces(s);
  }
  else
  {
    eL = evalLongRange(s);
    eS = evalShortRange(s);
  }
  stored_value_     = eL + eS + constEnergy;
  pending_value_ = stored_value_;
}

void PeriodicIntraCoulomb::notifyPerParticleListener()
{
  if (offload_enabled_)
    throw UniformAbortError(
        "PeriodicIntraCoulomb cannot support device_math and per particle reporting, set PeriodicIntraCoulomb and ParticleSystem A to no!");
  HamiltonianTerm::notifyPerParticleListener();
}

void PeriodicIntraCoulomb::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                          const std::vector<ValueHookVector<WorkFloatType>>& ion_observer_lists) const
{
  auto& o_head = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
  auto& p_head = particle_sets.getHead();
  assert(this == &operator_batch.getHead());

  auto center_count = (o_head.is_enabled ? p_head.particleCount() : Ps.particleCount());

  auto name(o_head.displayName());
  Vector<WorkFloatType>& center_values = o_head.batch_scratch_handle_.fetchResource().center_values;
  const auto& const_energy_pp      = o_head.batch_scratch_handle_.fetchResource().const_energy_pp;
  center_values.resize(center_count);

  auto eval_one_walker = [center_count, &center_values,
                          &const_energy_pp](const int iw, const PeriodicIntraCoulomb& intra_pot, const ParticleSystem& particle_set,
                                      Table2D<WorkFloatType>& short_by_particle) -> WorkFloatType {
    fullPrecisionReal Vsr = 0.0;
    fullPrecisionReal Vlr = 0.0;
    fullPrecisionReal Vc  = intra_pot.constEnergy;
    center_values.zero();
    {
      const FourierDensity& ParticleSk(particle_set.getStructFactor());
      if (ParticleSk.periodicity_kind == CELL_SLAB)
      {
        RUN_ABORT("PeriodicIntraCoulomb::evaluate_sp single particle traces have not been implemented for slab geometry");
      }
      else
      {
        for (int i = 0; i < center_count; i++)
        {
          center_values[i] += short_by_particle(i, iw);
          Vsr += short_by_particle(i, iw);
        }
        Vlr = intra_pot.lr_intra_->evaluateParticleEnergies(particle_set, particle_set, intra_pot.Zat, intra_pot.spec_charge, center_values.data());
      }
    }

    for (int i = 0; i < center_values.size(); ++i)
      center_values[i] += const_energy_pp[i];
    WorkFloatType value = Vsr + Vlr + Vc;

    return value;
  };
  Table2D<WorkFloatType> short_by_particle;
  if (o_head.is_enabled)
  {
    if (offload_enabled_)
      short_by_particle = batch_evalShortRangePerParticle_offload(operator_batch, particle_sets);
    else
      short_by_particle = batch_evalShortRangePerParticle(operator_batch, particle_sets);

    for (int iw = 0; iw < operator_batch.size(); iw++)
    {
      auto& intra_op  = operator_batch.getDowncastElement<PeriodicIntraCoulomb>(iw);
      intra_op.stored_value_ = eval_one_walker(iw, intra_op, particle_sets[iw], short_by_particle);
      for (const ValueHookVector<WorkFloatType>& probe : observers)
        probe.print_report(iw, name, center_values);
    }
  }
  else
  {
    auto& o_head = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
    assert(!o_head.is_enabled);

    for (auto& sample_idx : center_values)
      sample_idx = 0.5 * o_head.stored_value_;
    for (int iw = 0; iw < operator_batch.size(); iw++)
    {
      auto& intra_op  = operator_batch.getDowncastElement<PeriodicIntraCoulomb>(iw);
      intra_op.stored_value_ = o_head.stored_value_;
      for (const ValueHookVector<WorkFloatType>& probe : ion_observer_lists)
        probe.print_report(iw, name, center_values);
    }
  }
}

void PeriodicIntraCoulomb::accumulateIonForceTerms(ParticleSystem& P,
                                     ParticleSystem& ion_pset_ptr,
                                     TrialWF& psi,
                                     ParticleSystem::ParticleCoordList& direct_terms,
                                     ParticleSystem::ParticleCoordList& basis_terms)
{
  if (ForcesEnabled and !is_enabled)
    direct_terms -= ion_forces_;
}

SymmetricTensor<PeriodicIntraCoulomb::WorkFloatType, CORE_DIM> PeriodicIntraCoulomb::computeStressTensor(ParticleSystem& P)
{
  SymmetricTensor<WorkFloatType, CORE_DIM> stress_intra = 0.0;

  if (!dAA)
    dAA = PeriodicCoulombSingleton::getGradHandler(P);

  {
    const auto& dist_intra = P.getSelfDistTable(dist_intra_ID);
    SeparationTable::SeparationRow pair_dists(CenterTotal);
    SeparationTable::ShiftRow pair_disps(CenterTotal);
    for (int integer_part = 1; integer_part < CenterTotal; ++integer_part)
    {
      SymmetricTensor<WorkFloatType, CORE_DIM> energy_sum = 0.0;
      dist_intra.fillSepRow(P, integer_part, pair_dists, pair_disps, 0, integer_part);
      for (int other_part = 0; other_part < integer_part; ++other_part)
        energy_sum += P.Z[other_part] * dAA->evaluateShortRangeStrainDeriv(pair_disps[other_part], pair_dists[other_part]);
      stress_intra += P.Z[integer_part] * energy_sum;
    }
  }

  {
    const FourierDensity& ParticleSk(P.getStructFactor());
    for (int species1 = 0; species1 < target_species_count; species1++)
    {
      const WorkFloatType Z1 = spec_charge[species1];
      for (int species2 = species1; species2 < target_species_count; species2++)
      {
        SymmetricTensor<WorkFloatType, CORE_DIM> workspace_buf =
            dAA->evaluateVirialTensor(P.getSystemCell().getKVectors().getShellOffsets(), ParticleSk.density_real[species1],
                                ParticleSk.sk_density_imag[species1], ParticleSk.density_real[species2], ParticleSk.sk_density_imag[species2]);
        if (species2 == species1)
          workspace_buf *= 0.5;
        stress_intra += Z1 * spec_charge[species2] * workspace_buf;
      }
    }
  }

  {
    SymmetricTensor<WorkFloatType, CORE_DIM> const_stress_part = 0.0;
    SymmetricTensor<WorkFloatType, CORE_DIM> lr_at_zero     = dAA->evaluateLongRangeOriginStrainDeriv();

    for (int integer_part = 0; integer_part < CenterTotal; ++integer_part)
      const_stress_part += -.5 * P.Z[integer_part] * P.Z[integer_part] * lr_at_zero;

    SymmetricTensor<WorkFloatType, CORE_DIM> short_k0 = dAA->evaluateShortRangeKzeroStrainDeriv();

    for (int integer_part = 0; integer_part < CenterTotal; ++integer_part)
    {
      WorkFloatType v1 = 0.0;
      for (int species_idx = 0; species_idx < target_species_count; ++species_idx)
        v1 += -.5 * P.Z[integer_part] * SpeciesCount[species_idx] * spec_charge[species_idx];
      const_stress_part += v1 * short_k0;
    }

    stress_intra += const_stress_part;
  }

  return stress_intra;
}

void PeriodicIntraCoulomb::computeStressComponent(ParticleSystem& P,
                                        const int mu,
                                        const int nu,
                                        TrialWF& psi,
                                        ValueType& direct_term,
                                        ValueType& basis_corr_term)
{
  (void)psi;
  basis_corr_term = ValueType(0.0);

  if (is_enabled)
  {
    SymmetricTensor<WorkFloatType, CORE_DIM> stress_matrix = computeStressTensor(P);
    direct_term                                      = ValueType(stress_matrix(mu, nu));
  }
  else
  {
    SymmetricTensor<WorkFloatType, CORE_DIM> stress_matrix = computeStressTensor(Ps);
    direct_term                                      = ValueType(stress_matrix(mu, nu));
  }
}

void PeriodicIntraCoulomb::computeStressTensorTerms(ParticleSystem& P,
                                              TrialWF& psi,
                                              FullTensor<WorkFloatType, CORE_DIM>& direct_term,
                                              FullTensor<WorkFloatType, CORE_DIM>& basis_corr_term)
{
  (void)psi;
  basis_corr_term = 0.0;

  auto write_out_tensor = [&direct_term](const SymmetricTensor<WorkFloatType, CORE_DIM>& s) {
    for (int mu = 0; mu < CORE_DIM; ++mu)
      for (int nu = 0; nu < CORE_DIM; ++nu)
        direct_term(mu, nu) = s(mu, nu);
  };

  if (is_enabled)
  {
    write_out_tensor(computeStressTensor(P));
    return;
  }

  const auto& lattice_matrix = Ps.cellLattice().R;
  bool stress_reusable         = ion_stress_memo_valid_ && ion_stress_memo_pos_.size() == Ps.R.size();
  for (int mu = 0; stress_reusable && mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
      stress_reusable = stress_reusable && ion_stress_memo_lattice_(mu, nu) == lattice_matrix(mu, nu);
  for (int i = 0; stress_reusable && i < Ps.R.size(); ++i)
    stress_reusable = ion_stress_memo_pos_[i] == Ps.R[i];
  if (!stress_reusable)
  {
    ion_stress_memo_         = computeStressTensor(Ps);
    ion_stress_memo_pos_       = Ps.R;
    ion_stress_memo_lattice_ = lattice_matrix;
    ion_stress_memo_valid_   = true;
  }
  write_out_tensor(ion_stress_memo_);
}


void PeriodicIntraCoulomb::initSplit(ParticleSystem& ref_particle_set)
{
  SpeciesRegistry& species_registry(ref_particle_set.speciesRegistry());
  ChargeSlot = species_registry.registerAttribute("charge_unit_set");
  CenterTotal       = ref_particle_set.particleCount();
  target_species_count       = species_registry.TotalCount;


  spec_charge.resize(target_species_count);
  SpeciesCount.resize(target_species_count);
  for (int species_idx = 0; species_idx < target_species_count; species_idx++)
  {
    spec_charge[species_idx]      = species_registry(ChargeSlot, species_idx);
    SpeciesCount[species_idx] = ref_particle_set.species_population(species_idx);
  }

  SpeciesOfCenter.resize(CenterTotal);
  Zat.resize(CenterTotal);
  charge_offload = std::make_shared<Vector<WorkFloatType, PageLockedMappedAllocator<WorkFloatType>>>(CenterTotal);
  auto& charge_ref(*charge_offload);
  for (int iat = 0; iat < CenterTotal; iat++)
  {
    SpeciesOfCenter[iat] = ref_particle_set.SpeciesIndex[iat];
    Zat[iat]       = spec_charge[ref_particle_set.SpeciesIndex[iat]];
    charge_ref[iat]   = Zat[iat];
  }
  charge_ref.syncToDevice();

  lr_intra_ = PeriodicCoulombSingleton::getMainHandler(ref_particle_set);
  constEnergy = evalConstEnergy();
  cutoffRadius  = lr_intra_->get_cutoff();

  auto linear_grid = UniformGrid<WorkFloatType>();
  int ng      = ref_particle_set.cellLattice().grid_point_count;
  run_log() << "    PeriodicIntraCoulomb::initSplit\n  Setting a linear bin_counts=[0," << cutoffRadius
            << ") number of grid anchor_points =" << ng << std::endl;
  linear_grid.set(0, cutoffRadius, ng);

  if (rVs == nullptr)
    rVs = PeriodicCoulombSingleton::createRadialSpline(lr_intra_.get(), cutoffRadius, linear_grid);

  rv_offload_spline = std::make_shared<const OffloadRadialTable>(*rVs);

  if (ForcesEnabled)
  {
    dAA = PeriodicCoulombSingleton::getGradHandler(ref_particle_set);
    if (rv_force_spline == nullptr)
    {
      rv_force_spline = PeriodicCoulombSingleton::createRadialSpline(dAA.get(), cutoffRadius, linear_grid);
    }
  }
}


PeriodicIntraCoulomb::Result_t PeriodicIntraCoulomb::evalLongRangeWithForces(ParticleSystem& P)
{
  std::vector<FixedVector<WorkFloatType, DIM>> per_ion_gradient(P.particleCount());
  for (int species2 = 0; species2 < target_species_count; species2++)
  {
    WorkFloatType Z2 = spec_charge[species2];
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
      per_ion_gradient[iat] = FixedVector<WorkFloatType, DIM>(0.0);
    dAA->valueAndGradient(P, P, species2, Zat, per_ion_gradient);
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
      ion_forces_[iat] += Z2 * per_ion_gradient[iat];
  }
  return evalLongRange(P);
}


PeriodicIntraCoulomb::Result_t PeriodicIntraCoulomb::evalShortRangeWithForces(ParticleSystem& P)
{
  const auto& dist_intra(P.getSelfDistTable(dist_intra_ID));
  SeparationTable::SeparationRow pair_separation(CenterTotal);
  SeparationTable::ShiftRow dr(CenterTotal);
  fullPrecisionReal SR = 0.0;
  for (size_t integer_part = 1; integer_part < (CenterTotal / 2 + 1); integer_part++)
  {
    fullPrecisionReal energy_sum = 0.0;
    dist_intra.fillSepRow(P, integer_part, pair_separation, dr, 0, integer_part);
    for (size_t j = 0; j < integer_part; ++j)
    {
      WorkFloatType V, rV, rv_first_deriv, rv_second_deriv;
      WorkFloatType inv_radius = 1.0 / pair_separation[j];
      rV            = rv_force_spline->evaluateSpline(pair_separation[j], rv_first_deriv, rv_second_deriv);
      V             = rV * inv_radius;
      energy_sum += Zat[j] * rVs->evaluateSpline(pair_separation[j]) * inv_radius;

      PointVec per_ion_gradient = Zat[j] * Zat[integer_part] * (rv_first_deriv - V) * inv_radius * inv_radius * dr[j];
      ion_forces_[integer_part] += per_ion_gradient;
      ion_forces_[j] -= per_ion_gradient;
    }
    SR += Zat[integer_part] * energy_sum;

    const size_t mirror_part = CenterTotal - integer_part;
    if (integer_part == mirror_part)
      continue;

    energy_sum = 0.0;
    dist_intra.fillSepRow(P, mirror_part, pair_separation, dr, 0, mirror_part);
    for (size_t j = 0; j < mirror_part; ++j)
    {
      WorkFloatType V, rV, rv_first_deriv, rv_second_deriv;
      WorkFloatType inv_radius = 1.0 / pair_separation[j];
      rV            = rv_force_spline->evaluateSpline(pair_separation[j], rv_first_deriv, rv_second_deriv);
      V             = rV * inv_radius;
      energy_sum += Zat[j] * rVs->evaluateSpline(pair_separation[j]) * inv_radius;

      PointVec per_ion_gradient = Zat[j] * Zat[mirror_part] * (rv_first_deriv - V) * inv_radius * inv_radius * dr[j];
      ion_forces_[mirror_part] += per_ion_gradient;
      ion_forces_[j] -= per_ion_gradient;
    }
    SR += Zat[mirror_part] * energy_sum;
  }
  return SR;
}


PeriodicIntraCoulomb::Result_t PeriodicIntraCoulomb::evalConstEnergy(bool print_report)
{
  fullPrecisionReal ConstEnergy = 0.0;
  fullPrecisionReal v1;
  fullPrecisionReal lr_at_zero = lr_intra_->evaluateLongRange_r0();
  fullPrecisionReal short_k0 = lr_intra_->evaluateShortRangeKzero();

  if (!(is_planar)) {
    for (int integer_part = 0; integer_part < CenterTotal; integer_part++)
    {
      v1 = -.5 * Zat[integer_part] * Zat[integer_part] * lr_at_zero;
      ConstEnergy += v1;
    }
    if (print_report)
      run_log() << "   PBCAA self-interaction term " << ConstEnergy << std::endl;
    lattice_sum_ = 0.0;
    for (int i = 0; i < lr_intra_->Fk.size(); i++)
      lattice_sum_ += lr_intra_->Fk[i];
    lattice_sum_ = 0.5 * (lattice_sum_ - lr_at_zero - short_k0);
    for (int integer_part = 0; integer_part < CenterTotal; integer_part++)
    {
      v1 = 0.0;
      for (int species_idx = 0; species_idx < target_species_count; species_idx++)
        v1 += SpeciesCount[species_idx] * spec_charge[species_idx];
      v1 *= -.5 * Zat[integer_part] * short_k0;
      ConstEnergy += v1;
    }
    if (print_report)
      run_log() << "   PBCAA total constant " << ConstEnergy << std::endl;
  } else {
    for (int spec_index = 1; spec_index < target_species_count; spec_index++)
      if (spec_charge[spec_index] != spec_charge[0])
        throw std::runtime_error("is_planar assumes same charge");
    if (print_report)
    {
      run_log() << "    vlr(r->0) = " << lr_at_zero << std::endl;
      run_log() << "   1/V vsr_k0 = " << short_k0 << std::endl;
    }
    fullPrecisionReal Rws           = Ps.cellLattice().equal_volume_radius;
    fullPrecisionReal rv_short_at_ws_radius = Rws * lr_intra_->tally_walker_energies(Rws, 1.0 / Rws);
    if (rv_short_at_ws_radius > 1e-6)
    {
      std::ostringstream msg;
      msg << std::setprecision(14);
      msg << "Ewald alpha = " << rv_short_at_ws_radius << " is too small" << std::endl;
      msg << "Short-range potential r*vsr(r) = " << rv_short_at_ws_radius << " at image radius r=" << Rws << std::endl;
      throw std::runtime_error(msg.str());
    }
    v1 = lr_intra_->evaluate_slab_origin(Ps.getSystemCell().getKVectors().getShellOffsets());
    if (print_report)
      run_log() << "   LR Madelung = " << v1 << std::endl;
    lattice_sum_ = 0.5 * (v1 - lr_at_zero);
    ConstEnergy             = CenterTotal * lattice_sum_;
  }
  return ConstEnergy;
}


PeriodicIntraCoulomb::Result_t PeriodicIntraCoulomb::evalShortRange(const ParticleSystem& P) const
{
  ScopedWallTimer timer_scope_guard(short_range_timer_);
  const auto& dist_intra(P.getSelfDistTable(dist_intra_ID));
  fullPrecisionReal SR = 0.0;
#pragma omp parallel reduction(+ : SR)
  {
    SeparationTable::SeparationRow pair_separation(CenterTotal);
    SeparationTable::ShiftRow pair_displacements(CenterTotal);
#pragma omp for
    for (size_t integer_part = 1; integer_part < (CenterTotal / 2 + 1); integer_part++)
    {
      fullPrecisionReal energy_sum = 0.0;
      dist_intra.fillSepRow(P, integer_part, pair_separation, pair_displacements, 0, integer_part);
      for (size_t j = 0; j < integer_part; ++j)
        energy_sum += Zat[j] * rVs->evaluateSpline(pair_separation[j]) / pair_separation[j];
      SR += Zat[integer_part] * energy_sum;

      const size_t mirror_part = CenterTotal - integer_part;
      if (integer_part == mirror_part)
        continue;

      energy_sum = 0.0;
      dist_intra.fillSepRow(P, mirror_part, pair_separation, pair_displacements, 0, mirror_part);
      for (size_t j = 0; j < mirror_part; ++j)
        energy_sum += Zat[j] * rVs->evaluateSpline(pair_separation[j]) / pair_separation[j];
      SR += Zat[mirror_part] * energy_sum;
    }
  }
  return SR;
}

#pragma omp declare target
inline bool foldedPairIndex(const size_t row, const size_t col, const size_t n, size_t& i, size_t& j)
{
  if (row == col || (row * 2 + 1 == n && col > row))
    return false;
  i = row < col ? row : n - 1 - row;
  j = row < col ? col : n - 1 - col;
  return true;
}
#pragma omp end declare target

std::vector<PeriodicIntraCoulomb::Result_t> PeriodicIntraCoulomb::batch_evalShortRange_offload(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                                    const RefListWithHead<ParticleSystem>& particle_sets)
{
  const size_t nw  = operator_batch.size();
  auto& p_head   = particle_sets.getHead();
  auto& intra_head = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
  ScopedWallTimer timer_scope_guard(intra_head.short_range_timer_);

  RefListWithHead<SeparationTable> sep_tables(p_head.distanceTableFor(intra_head.dist_intra_ID));
  sep_tables.reserve(particle_sets.size());
  for (ParticleSystem& p : particle_sets)
    sep_tables.push_back(p.distanceTableFor(intra_head.dist_intra_ID));

  auto& dist_intra_head = dynamic_cast<SeparationTableAA&>(p_head.distanceTableFor(intra_head.dist_intra_ID));

  const size_t chunk_len = intra_head.offload_row_block_;

  auto& batch_resource                = intra_head.batch_scratch_handle_.fetchResource();
  auto& walker_values_offload        = batch_resource.walker_values_offload;
  auto& batch_distances_subset   = batch_resource.batch_distances_subset;
  const size_t total_count      = p_head.particleCount();
  const size_t total_count_half = (total_count + 1) / 2;
  const size_t padded_width     = paddedElemCount<WorkFloatType>(total_count);
  const size_t chunk_count     = (total_count_half + chunk_len - 1) / chunk_len;
  const size_t buf_size_needed  = nw * std::min(chunk_len, total_count_half) * padded_width;
  if (batch_distances_subset.size() < buf_size_needed)
    batch_distances_subset.resize(buf_size_needed);

  const auto m_Y         = intra_head.rv_offload_spline->get_values().data();
  const auto m_curv        = intra_head.rv_offload_spline->get_curv().data();
  const auto left_end_derivative = intra_head.rv_offload_spline->get_start_slope();
  const auto tail_value = intra_head.rv_offload_spline->get_tail_value();
  const auto lower_edge       = intra_head.rv_offload_spline->get_lower_edge();
  const auto upper_edge       = intra_head.rv_offload_spline->get_upper_edge();
  const auto X           = intra_head.rv_offload_spline->get_nodes().data();
  const auto inv_step   = intra_head.rv_offload_spline->get_inv_step();
  const auto Zat         = intra_head.charge_offload->data();

  {
    walker_values_offload.resize(nw);
    std::fill_n(walker_values_offload.data(), nw, 0);
    auto value_data_ptr = walker_values_offload.data();
    walker_values_offload.syncToDevice();

    for (size_t chunk_number = 0; chunk_number < chunk_count; chunk_number++)
    {
      const size_t first           = chunk_number * chunk_len;
      const size_t last            = std::min(first + chunk_len, total_count_half);
      const size_t this_chunk_len = last - first;

      dist_intra_head.batch_evalSeparationsInRange(sep_tables, particle_sets, first, last, batch_distances_subset);
      auto* batch_separations = batch_distances_subset.data();

      ScopedWallTimer offload_timed_section(intra_head.offload_stopwatch_);

      #pragma omp target teams distribute num_teams(nw)
      for (std::uint32_t iw = 0; iw < nw; iw++)
      {
        const auto* const walker_separations = batch_separations + padded_width * iw * this_chunk_len;
        fullPrecisionReal SR = 0.0;
        #pragma omp parallel for reduction(+ : SR)
        for (std::uint32_t col_index = 0; col_index < total_count; col_index++)
          for (std::uint32_t subset_row = first; subset_row < last; subset_row++)
          {
            const WorkFloatType pair_separation = walker_separations[padded_width * (last - 1 - subset_row) + col_index];
            size_t i, j;
            if (!foldedPairIndex(subset_row, col_index, total_count, i, j))
              continue;

            SR += Zat[i] * Zat[j] *
                OffloadRadialTable::evaluateSpline(lower_edge, upper_edge, X, inv_step, m_Y, m_curv, left_end_derivative, tail_value, pair_separation) / pair_separation;
          }
        value_data_ptr[iw] += SR;
      }
    }

    walker_values_offload.syncFromDevice();
  }
  return std::vector<Result_t>(walker_values_offload.data(), walker_values_offload.data() + nw);
}

Table2D<PeriodicIntraCoulomb::Result_t> PeriodicIntraCoulomb::batch_evalShortRangePerParticle_offload(
    const RefListWithHead<HamiltonianTerm>& operator_batch,
    const RefListWithHead<ParticleSystem>& particle_sets)
{
  throw std::runtime_error(
      "CoulombPBCAA_offload and measurements requiring per particle energies are not currently supported!");

  return {};
}

Table2D<PeriodicIntraCoulomb::WorkFloatType> PeriodicIntraCoulomb::batch_evalShortRangePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                                                  const RefListWithHead<ParticleSystem>& particle_sets)
{
  auto& o_head         = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
  auto& p_head         = particle_sets.getHead();
  const size_t total_count = p_head.particleCount();
  const int walker_population  = operator_batch.size();
  Table2D<WorkFloatType> short_by_particle(total_count, walker_population);

  auto center_count = p_head.particleCount();

  SeparationTable::SeparationRow distance_row(center_count);
  SeparationTable::ShiftRow displacement_row(center_count);
  for (int iw = 0; iw < walker_population; ++iw)
  {
    ParticleSystem& particle_set = particle_sets[iw];
    const auto& dist_intra(particle_set.getSelfDistTable(o_head.dist_intra_ID));
    WorkFloatType z;

    for (int integer_part = 1; integer_part < center_count; integer_part++)
    {
      z = 0.5 * o_head.Zat[integer_part];
      dist_intra.fillSepRow(particle_set, integer_part, distance_row, displacement_row, 0, integer_part);
      for (int other_part = 0; other_part < integer_part; ++other_part)
      {
        const auto& distance = distance_row[other_part];
        WorkFloatType pair_energy     = z * o_head.Zat[other_part] * o_head.rVs->evaluateSpline(distance) / distance;
        short_by_particle(integer_part, iw) += pair_energy;
        short_by_particle(other_part, iw) += pair_energy;
      }
    }
  }
  return short_by_particle;
}

PeriodicIntraCoulomb::Result_t PeriodicIntraCoulomb::evalLongRange(const ParticleSystem& P) const
{
  ScopedWallTimer timer_scope_guard(long_range_timer_);
  fullPrecisionReal res = 0.0;
  const FourierDensity& ParticleSk(P.getStructFactor());
  if (is_planar)
  {
    const auto& kpoint_table = P.getSystemCell().getKVectors();
    const auto& box_lattice  = P.getLongRangeBox();
    const auto& dist_intra(P.getSelfDistTable(dist_intra_ID));
    SeparationTable::SeparationRow pair_separation(CenterTotal);
    SeparationTable::ShiftRow dr(CenterTotal);
    ModePhaseTable<CORE_DIM, 64, WorkFloatType> phase_table_1d(kpoint_table.getIndexMax());
    for (int iat = 1; iat < CenterTotal; ++iat)
    {
      dist_intra.fillSepRow(P, iat, pair_separation, dr, 0, iat);
      res += Zat[iat] * lr_intra_->evaluate_slab_potential(box_lattice, kpoint_table, dr, iat, Zat.data(), phase_table_1d);
    }
  }
  else
  {
    for (int species1 = 0; species1 < target_species_count; species1++)
    {
      fullPrecisionReal Z1 = spec_charge[species1];
      for (int species2 = species1; species2 < target_species_count; species2++)
      {
        fullPrecisionReal workspace_buf = lr_intra_->tally_walker_energies(P.getSystemCell().getKVectors().getShellOffsets(), ParticleSk.density_real[species1],
                                          ParticleSk.sk_density_imag[species1], ParticleSk.density_real[species2], ParticleSk.sk_density_imag[species2]);
        if (species2 == species1)
          workspace_buf *= 0.5;
        res += Z1 * spec_charge[species2] * workspace_buf;
      }
    }
  }
  return res;
}

std::unique_ptr<HamiltonianTerm> PeriodicIntraCoulomb::makeReplica(ParticleSystem& qp) const
{
  return std::make_unique<PeriodicIntraCoulomb>(*this);
}

void PeriodicIntraCoulomb::registerResources(WorkspacePool& resource_bundle) const
{
  auto fresh_workspace = std::make_unique<PeriodicIntraCoulombBatchScratch>();
  if (hasAnyListener())
    evalPerParticleConstEnergy(fresh_workspace->const_energy_pp);
  auto resource_slot = resource_bundle.registerWorkspace(std::move(fresh_workspace));
}

void PeriodicIntraCoulomb::borrowResource(WorkspacePool& resource_bundle,
                                   const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& o_head          = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
  o_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<PeriodicIntraCoulombBatchScratch>();
}

void PeriodicIntraCoulomb::returnResource(WorkspacePool& resource_bundle,
                                   const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& o_head = operator_batch.getDowncastHead<PeriodicIntraCoulomb>();
  resource_bundle.returnWorkspace(o_head.batch_scratch_handle_);
}

void PeriodicIntraCoulomb::evalPerParticleConstEnergy(Vector<WorkFloatType>& const_energy_pp) const
{
  fullPrecisionReal v1;
  fullPrecisionReal lr_at_zero = lr_intra_->evaluateLongRange_r0();
  fullPrecisionReal short_k0 = lr_intra_->evaluateShortRangeKzero();

  if (is_planar)
    throw std::runtime_error("Batched per particle eval is not supported for is_planar");
  else
  {
    const_energy_pp.resize(CenterTotal, 0.0);
    for (int integer_part = 0; integer_part < CenterTotal; integer_part++)
    {
      v1 = -.5 * Zat[integer_part] * Zat[integer_part] * lr_at_zero;
      const_energy_pp[integer_part] += v1;
    }
    for (int integer_part = 0; integer_part < CenterTotal; integer_part++)
    {
      v1 = 0.0;
      for (int species_idx = 0; species_idx < target_species_count; species_idx++)
        v1 += SpeciesCount[species_idx] * spec_charge[species_idx];
      v1 *= -.5 * Zat[integer_part] * short_k0;
      const_energy_pp[integer_part] += v1;
    }
  }
}
}
