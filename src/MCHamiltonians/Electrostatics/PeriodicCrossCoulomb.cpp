
#include <WorkspacePool.h>
#include "PeriodicCrossCoulomb.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "Transport/MpiContext.h"
#include "MiscTools/TraceScopeLog.h"

namespace simlib
{
struct PeriodicCrossCoulomb::PeriodicCrossBatchResource : public ReusableObject
{
  std::unique_ptr<ReusableObject> makeReplica() const override
  {
    return std::make_unique<PeriodicCrossBatchResource>(*this);
  }
  PeriodicCrossBatchResource() : ReusableObject("PeriodicCrossCoulomb") {}

  Vector<WorkFloatType> ion_sample_buffer;
  Vector<WorkFloatType> elec_sample_buffer;
  Vector<WorkFloatType> ion_const_terms;
  Vector<WorkFloatType> elec_const_terms;
};

PeriodicCrossCoulomb::PeriodicCrossCoulomb(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref, bool with_forces)
    : ForceContribution(ion_pset_ptr, electron_particle_ref),
      distTableIndex(electron_particle_ref.attachDistTable(ion_pset_ptr)),
      constEnergy(0.0),
      ForcesEnabled(with_forces),
      ElecSet(electron_particle_ref),
      ion_particles_(ion_pset_ptr)
{
  ScopeTracer PRE("PeriodicCrossCoulomb", "PeriodicCrossCoulomb");
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(ion_pset_ptr, electron_particle_ref);
  initSplit(electron_particle_ref);
  output_prefix_ = "Flocal";
  run_log() << "  CutRadius                " << cutoffRadius << std::endl;
  run_log() << "  Maximum K shell     " << AB->ShellCount << std::endl;
  run_log() << "  Number of k vectors " << AB->Fk.size() << std::endl;
}

std::unique_ptr<HamiltonianTerm> PeriodicCrossCoulomb::makeReplica(ParticleSystem& qp) const { return std::make_unique<PeriodicCrossCoulomb>(*this); }

PeriodicCrossCoulomb::~PeriodicCrossCoulomb() = default;

void PeriodicCrossCoulomb::accumulateIonForceTerms(ParticleSystem& P,
                                     ParticleSystem& ion_pset_ptr,
                                     TrialWF& psi,
                                     ParticleSystem::ParticleCoordList& direct_terms,
                                     ParticleSystem::ParticleCoordList& basis_terms)
{
  if (ForcesEnabled)
  {
    ion_forces_ = 0.0;
    stored_value_  = evalLongRangeWithForces(P) + evalShortRangeWithForces(P) + constEnergy;
    direct_terms -= ion_forces_;
  }
}

void PeriodicCrossCoulomb::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = plist.add(tally_label_.c_str());
  if (ForcesEnabled)
    appendForceObservables(plist);
}

PeriodicCrossCoulomb::Result_t PeriodicCrossCoulomb::tally_walker_energies(ParticleSystem& P)
{
  if (ForcesEnabled)
  {
    ion_forces_ = 0.0;
    stored_value_  = evalLongRangeWithForces(P) + evalShortRangeWithForces(P) + constEnergy;
  }
  else
    stored_value_ = evalLongRange(P) + evalShortRange(P) + constEnergy;
  return stored_value_;
}

void PeriodicCrossCoulomb::notifyPerParticleListener()
{
  HamiltonianTerm::notifyPerParticleListener();
}


void PeriodicCrossCoulomb::batch_evaluatePerParticle(const RefListWithHead<HamiltonianTerm>& operator_batch,
                                          const RefListWithHead<ParticleSystem>& particle_sets,
                                          const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                          const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) const
{
  auto& o_head = operator_batch.getDowncastHead<PeriodicCrossCoulomb>();
  auto& p_head = particle_sets.getHead();
  assert(this == &operator_batch.getHead());

  auto center_count            = p_head.particleCount();
  auto& name                  = o_head.tally_label_;
  auto& batch_resource                = o_head.batch_scratch_handle_.fetchResource();
  Vector<WorkFloatType>& elec_sample = batch_resource.elec_sample_buffer;
  Vector<WorkFloatType>& ion_sample = batch_resource.ion_sample_buffer;
  const auto& elec_consts       = batch_resource.elec_const_terms;
  const auto& ion_consts       = batch_resource.ion_const_terms;
  auto species_tally            = p_head.speciesRegistry().particleCount();
  elec_sample.resize(NumElecs);
  ion_sample.resize(SetACount);

  auto eval_one_walker = [name, &elec_sample, &ion_sample, &elec_consts,
                          &ion_consts](const int walker_slot, const PeriodicCrossCoulomb& cross_op, const ParticleSystem& particle_set,
                                      const std::vector<ValueHookVector<WorkFloatType>>& observers,
                                      const std::vector<ValueHookVector<WorkFloatType>>& ion_observers) -> WorkFloatType {
    WorkFloatType Vsr = 0.0;
    WorkFloatType Vlr = 0.0;
    WorkFloatType Vc  = cross_op.constEnergy;
    std::fill(elec_sample.begin(), elec_sample.end(), 0.0);
    std::fill(ion_sample.begin(), ion_sample.end(), 0.0);
    auto& source_particles = cross_op.getIonParticleSet();
    {
      const auto& cross_table(particle_set.getCrossDistTable(cross_op.distTableIndex));
      WorkFloatType z;
      for (size_t b = 0; b < particle_set.particleCount(); ++b)
      {
        z                = 0.5 * cross_op.Qat[b];
        const auto& pair_separation = cross_table.distanceRowAt(b);
        for (size_t a = 0; a < source_particles.particleCount(); ++a)
        {
          Result_t pair_energy = z * cross_op.Zat[a] * cross_op.Vat[a]->evaluateSpline(pair_separation[a]) / pair_separation[a];
          ion_sample[a] += pair_energy;
          elec_sample[b] += pair_energy;
          Vsr += pair_energy;
        }
      }
      Vsr *= 2.0;
    }
    {
      const FourierDensity& IonStruct(source_particles.getStructFactor());
      if (IonStruct.periodicity_kind == CELL_SLAB)
      {
        RUN_ABORT("PeriodicCrossCoulomb::evaluate_sp single particle traces have not been implemented for slab geometry");
      }
      else
      {
        Vlr += cross_op.AB->evaluateParticleEnergies(particle_set, source_particles, cross_op.Qat, cross_op.spec_charge, elec_sample.data());
        Vlr += cross_op.AB->evaluateParticleEnergies(source_particles, particle_set, cross_op.Zat, cross_op.ElecCharges, ion_sample.data());
      }
    }
    for (int i = 0; i < elec_sample.size(); ++i)
      elec_sample[i] += elec_consts[i];
    for (int i = 0; i < ion_sample.size(); ++i)
      ion_sample[i] += ion_consts[i];
    WorkFloatType value = Vsr + Vlr + Vc;
    for (const ValueHookVector<WorkFloatType>& probe : observers)
      probe.print_report(walker_slot, name, elec_sample);
    for (const ValueHookVector<WorkFloatType>& ion_observer : ion_observers)
      ion_observer.print_report(walker_slot, name, ion_sample);
    return value;
  };

  for (int iw = 0; iw < operator_batch.size(); iw++)
  {
    auto& walker_cross_op  = operator_batch.getDowncastElement<PeriodicCrossCoulomb>(iw);
    walker_cross_op.stored_value_ = eval_one_walker(iw, walker_cross_op, particle_sets[iw], observers, ion_observers);
  }
}

PeriodicCrossCoulomb::Result_t PeriodicCrossCoulomb::evalConstEnergy(const ParticleSystem& ElecSet, bool print_report)
{
  int target_elec_count = ElecSet.particleCount();
  int source_ion_count = ion_particles_.particleCount();
  fullPrecisionReal ConstEnergy = 0.0;
  fullPrecisionReal short_k0  = AB->evaluateShortRangeKzero();
  fullPrecisionReal v1;
  for (int i = 0; i < target_elec_count; ++i)
  {
    v1 = 0.0;
    for (int s = 0; s < SpeciesATotal; s++)
      v1 += IonCountPerSpecies[s] * spec_charge[s];
    v1 *= -.5 * Qat[i] * short_k0;
    ConstEnergy += v1;
  }
  for (int i = 0; i < source_ion_count; ++i)
  {
    v1 = 0.0;
    for (int s = 0; s < SpeciesBTotal; s++)
      v1 += ElecCountPerSpecies[s] * ElecCharges[s];
    v1 *= -.5 * Zat[i] * short_k0;
    ConstEnergy += v1;
  }
  if (print_report)
    run_log() << "   Constant of PBCAB " << ConstEnergy << std::endl;
  return ConstEnergy;
}


PeriodicCrossCoulomb::Result_t PeriodicCrossCoulomb::evalShortRange(ParticleSystem& P)
{
  constexpr fullPrecisionReal cnil(0);
  const auto& cross_table(P.getCrossDistTable(distTableIndex));
  fullPrecisionReal res = cnil;
  for (size_t b = 0; b < NumElecs; ++b)
  {
    const auto& pair_separation = cross_table.distanceRowAt(b);
    fullPrecisionReal energy_sum   = cnil;
    for (size_t a = 0; a < SetACount; ++a)
      energy_sum += Zat[a] * Vat[a]->evaluateSpline(pair_separation[a]) / pair_separation[a];
    res += energy_sum * Qat[b];
  }
  return res;
}


PeriodicCrossCoulomb::Result_t PeriodicCrossCoulomb::evalLongRange(ParticleSystem& P)
{
  fullPrecisionReal res = 0.0;
  const FourierDensity& IonStruct(ion_particles_.getStructFactor());
  const FourierDensity& ElecStruct(P.getStructFactor());
  if (IonStruct.periodicity_kind == CELL_SLAB)
    throw std::runtime_error(
        "PeriodicCrossCoulomb::evalLongRange IonStruct.periodicity_kind == CELL_SLAB case not implemented. There was an implementation "
        "with complex-valued backingStore that may be resurrected using real-valued backingStore.");
  else
  {
    for (int i = 0; i < SpeciesATotal; i++)
    {
      fullPrecisionReal energy_sum = 0.0;
      for (int j = 0; j < SpeciesBTotal; j++)
        energy_sum += ElecCharges[j] *
            AB->tally_walker_energies(ion_particles_.getSystemCell().getKVectors().getShellOffsets(), IonStruct.density_real[i], IonStruct.sk_density_imag[i],
                         ElecStruct.density_real[j], ElecStruct.sk_density_imag[j]);
      res += spec_charge[i] * energy_sum;
    }
  }
  return res;
}


PeriodicCrossCoulomb::Result_t PeriodicCrossCoulomb::evalLongRangeWithForces(ParticleSystem& P)
{
  std::vector<FixedVector<WorkFloatType, DIM>> per_ion_gradient(ion_particles_.particleCount());
  for (int j = 0; j < SpeciesBTotal; j++)
  {
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
      per_ion_gradient[iat] = FixedVector<WorkFloatType, DIM>(0.0, 0.0, 0.0);
    dAB->valueAndGradient(ion_particles_, P, j, Zat, per_ion_gradient);
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
      ion_forces_[iat] += ElecCharges[j] * per_ion_gradient[iat];
  }
  return evalLongRange(P);
}

template<typename ChargeTable, typename CountTable, typename AtomChargeTable>
static void fillChargeTables(ParticleSystem& particle_group,
                             int charge_slot,
                             int species_count,
                             ChargeTable& species_charges,
                             CountTable& species_counts,
                             int atom_count,
                             AtomChargeTable& atom_charges)
{
  SpeciesRegistry& species_set(particle_group.speciesRegistry());
  for (int species_idx = 0; species_idx < species_count; species_idx++)
  {
    species_charges[species_idx] = species_set(charge_slot, species_idx);
    species_counts[species_idx]  = particle_group.species_population(species_idx);
  }
  for (int iat = 0; iat < atom_count; iat++)
    atom_charges[iat] = species_charges[particle_group.SpeciesIndex[iat]];
}

void PeriodicCrossCoulomb::initSplit(ParticleSystem& P)
{
  SpeciesRegistry& ionSpeciesSet(ion_particles_.speciesRegistry());
  SpeciesRegistry& elecSpeciesSet(P.speciesRegistry());
  int IonChargeSlot = ionSpeciesSet.registerAttribute("charge_unit_set");
  int ElecChargeSlot = elecSpeciesSet.registerAttribute("charge_unit_set");
  SetACount                = ion_particles_.particleCount();
  NumElecs                = P.particleCount();
  SpeciesATotal           = ionSpeciesSet.TotalCount;
  SpeciesBTotal           = elecSpeciesSet.TotalCount;
  Zat.resize(SetACount);
  spec_charge.resize(SpeciesATotal);
  Qat.resize(NumElecs);
  ElecCharges.resize(SpeciesBTotal);
  IonCountPerSpecies.resize(SpeciesATotal);
  ElecCountPerSpecies.resize(SpeciesBTotal);
  fillChargeTables(ion_particles_, IonChargeSlot, SpeciesATotal, spec_charge, IonCountPerSpecies, SetACount, Zat);
  fillChargeTables(P, ElecChargeSlot, SpeciesBTotal, ElecCharges, ElecCountPerSpecies, NumElecs, Qat);

  kc_mismatch =
      (std::abs(ion_particles_.cellLattice().LR_recip_cutoff - P.cellLattice().LR_recip_cutoff) > std::numeric_limits<WorkFloatType>::epsilon());
  min_k_cutoff = std::min(ion_particles_.cellLattice().LR_recip_cutoff, P.cellLattice().LR_recip_cutoff);
  AB      = PeriodicCoulombSingleton::getMainHandler(P);
  constEnergy = evalConstEnergy(P);
  cutoffRadius  = AB->get_cutoff();
  auto linear_grid  = UniformGrid<WorkFloatType>();
  const int ng = P.cellLattice().grid_point_count;
  run_log() << "    PeriodicCrossCoulomb::initSplit\n  Setting a linear bin_counts=[0," << cutoffRadius
            << ") number of grid anchor_points =" << ng << std::endl;
  linear_grid.set(0, cutoffRadius, ng);
  if (V0 == nullptr)
  {
    V0 = PeriodicCoulombSingleton::createRadialSpline(AB.get(), cutoffRadius, linear_grid);
    if (Vat.size())
    {
      RUN_ABORT("PeriodicCrossCoulomb::initSplit.  Vat is not empty\n");
    }
    Vat.resize(SetACount, V0.get());
    ShortSplines.resize(SpeciesATotal);
  }

  if (ForcesEnabled)
  {
    dAB = PeriodicCoulombSingleton::getGradHandler(P);
    if (fV0 == nullptr)
      fV0 = PeriodicCoulombSingleton::createRadialSpline(dAB.get(), cutoffRadius, linear_grid);
    if (lrBaseDeriv == nullptr)
      lrBaseDeriv = PeriodicCoulombSingleton::createRadialDerivSpline(dAB.get(), cutoffRadius, linear_grid);
    if (lrPerIon.size())
    {
      RUN_ABORT("PeriodicCrossCoulomb::initSplit.  Vat is not empty\n");
    }
    lrPerIon.resize(SetACount, fV0.get());
    lrDerivIon.resize(SetACount, lrBaseDeriv.get());
    lrPerSpec.resize(SpeciesATotal);
    lrDerivSpec.resize(SpeciesATotal);
  }
}

void PeriodicCrossCoulomb::add(int speciesOrdinal, std::unique_ptr<RadialSplineType>&& short_pot)
{
  const int GridSampleCap = 10000;
  const size_t ng         = std::min(GridSampleCap, static_cast<int>(cutoffRadius / 1e-3) + 1);
  run_log() << "    PeriodicCrossCoulomb::add \n Setting a linear bin_counts=[0," << cutoffRadius << ") number of bin_counts =" << ng
            << std::endl;
  auto radial_linear_grid = UniformGrid<WorkFloatType>();
  radial_linear_grid.set(0.0, cutoffRadius, ng);
  WorkFloatType dr = radial_linear_grid[1] - radial_linear_grid[0];
  if (ShortSplines[speciesOrdinal] == nullptr)
  {
    V0.reset();

    run_log() << "    Creating the short-range pseudopotential for species " << speciesOrdinal << std::endl;
    std::vector<WorkFloatType> v(ng);
    for (int ig = 1; ig < ng - 2; ig++)
    {
      WorkFloatType r = radial_linear_grid[ig];
      v[ig] = -r * AB->evaluateLongRange(r) + short_pot->evaluateSpline(r);
    }
    v[0] = 2.0 * v[1] - v[2];
    v[ng - 2]      = 0.0;
    v[ng - 1]      = 0.0;
    WorkFloatType boundary_slope = (v[1] - v[0]) / dr;
    auto short_spline     = std::make_unique<RadialSplineType>(radial_linear_grid.makeReplica(), v);
    short_spline->spline(0, boundary_slope, ng - 1, 0.0);
    for (int iat = 0; iat < SetACount; iat++)
    {
      if (ion_particles_.SpeciesIndex[iat] == speciesOrdinal)
        Vat[iat] = short_spline.get();
    }
    ShortSplines[speciesOrdinal] = std::move(short_spline);
  }

  if (ForcesEnabled && lrPerSpec[speciesOrdinal] == nullptr)
  {
    run_log() << "    Creating the short-range pseudopotential derivatives for species " << speciesOrdinal << std::endl;
    std::vector<WorkFloatType> v(ng);
    std::vector<WorkFloatType> dv(ng);

    WorkFloatType short_val(0), short_deriv(0), short_curv(0);
    WorkFloatType lr_pot_value(0), lr_pot_slope(0);
    for (int ig = 1; ig < ng - 2; ig++)
    {
      WorkFloatType r = radial_linear_grid[ig];
      short_val   = short_pot->evaluateSpline(r, short_deriv, short_curv);
      lr_pot_value     = dAB->evaluateLongRange(r);
      lr_pot_slope   = dAB->longDeriv(r);

      v[ig]  = short_val - r * lr_pot_value;
      dv[ig] = short_deriv - (lr_pot_value + lr_pot_slope * r);
    }
    v[0]      = 2.0 * v[1] - v[2];
    v[ng - 2] = 0.0;
    v[ng - 1] = 0.0;

    dv[0]      = 2.0 * dv[1] - dv[2];
    dv[ng - 2] = 0;
    dv[ng - 1] = 0;

    auto lrSpline  = std::make_unique<RadialSplineType>(radial_linear_grid.makeReplica(), v);
    auto lrDerivSpline = std::make_unique<RadialSplineType>(radial_linear_grid.makeReplica(), dv);

    WorkFloatType origin_rate = (dv[1] - dv[0]) / dr;

    lrSpline->spline(0, dv[0], ng - 1, 0.0);
    lrDerivSpline->spline(0, origin_rate, ng - 1, 0.0);

    for (int iat = 0; iat < SetACount; iat++)
    {
      if (ion_particles_.SpeciesIndex[iat] == speciesOrdinal)
      {
        lrPerIon[iat]  = lrSpline.get();
        lrDerivIon[iat] = lrDerivSpline.get();
      }
    }
    lrPerSpec[speciesOrdinal]  = std::move(lrSpline);
    lrDerivSpec[speciesOrdinal] = std::move(lrDerivSpline);
  }

  if (ForcesEnabled)
  {
    if (CORE::GlobalMpiContext->rank() == 0)
    {
      FILE* dump_file = fopen("Vlocal.dat", "w");
      for (WorkFloatType r = 1.0e-8; r < cutoffRadius; r += 1.0e-2)
      {
        WorkFloatType rv_first_deriv, rv_second_deriv;
        WorkFloatType Vr = Vat[0]->evaluateSpline(r, rv_first_deriv, rv_second_deriv);
        Vr          = Vat[0]->evaluateSpline(r);
        fprintf(dump_file, "%1.8e %1.12e %1.12e %1.12e\n", r, Vr, rv_first_deriv, rv_second_deriv);
      }
      fclose(dump_file);
    }
  }
}

PeriodicCrossCoulomb::Result_t PeriodicCrossCoulomb::evalShortRangeWithForces(ParticleSystem& P)
{
  constexpr fullPrecisionReal cnil(0);
  const auto& cross_table(P.getCrossDistTable(distTableIndex));
  fullPrecisionReal res = cnil;
  fullPrecisionReal rV(0);
  fullPrecisionReal frV(0), lrDerivVal(0);
  fullPrecisionReal inv_radius(1.0);
  fullPrecisionReal force_coeff(0.0);
  for (size_t b = 0; b < NumElecs; ++b)
  {
    const auto& pair_separation = cross_table.distanceRowAt(b);
    const auto& dr   = cross_table.getShiftRow(b);
    fullPrecisionReal energy_sum   = cnil;
    for (size_t a = 0; a < SetACount; ++a)
    {
      inv_radius = 1.0 / pair_separation[a];
      rV   = Vat[a]->evaluateSpline(pair_separation[a]);
      frV  = lrPerIon[a]->evaluateSpline(pair_separation[a]);
      lrDerivVal = lrDerivIon[a]->evaluateSpline(pair_separation[a]);
      force_coeff = Qat[b] * Zat[a] * (lrDerivVal - frV * inv_radius) * inv_radius;
      ion_forces_[a][0] -= force_coeff * dr[a][0] * inv_radius;
      ion_forces_[a][1] -= force_coeff * dr[a][1] * inv_radius;
      ion_forces_[a][2] -= force_coeff * dr[a][2] * inv_radius;
      energy_sum += Zat[a] * rV * inv_radius;
    }
    res += energy_sum * Qat[b];
  }
  return res;
}

void PeriodicCrossCoulomb::evalPerParticleConstEnergy(Vector<WorkFloatType>& ion_const_terms, Vector<WorkFloatType>& elec_const_terms) const
{
  int target_elec_count = ElecSet.particleCount();
  int source_ion_count = ion_particles_.particleCount();
  elec_const_terms.resize(target_elec_count, 0.0);
  ion_const_terms.resize(source_ion_count, 0.0);

  WorkFloatType short_k0 = AB->evaluateShortRangeKzero();
  WorkFloatType v1;
  for (int i = 0; i < target_elec_count; ++i)
  {
    v1 = 0.0;
    for (int s = 0; s < SpeciesATotal; s++)
      v1 += IonCountPerSpecies[s] * spec_charge[s];
    v1 *= -.5 * Qat[i] * short_k0;
    elec_const_terms[i] = v1;
  }
  for (int i = 0; i < source_ion_count; ++i)
  {
    v1 = 0.0;
    for (int s = 0; s < SpeciesBTotal; s++)
      v1 += ElecCountPerSpecies[s] * ElecCharges[s];
    v1 *= -.5 * Zat[i] * short_k0;
    ion_const_terms[i] = v1;
  }
}

SymmetricTensor<PeriodicCrossCoulomb::WorkFloatType, CORE_DIM> PeriodicCrossCoulomb::computeStressTensor(ParticleSystem& P)
{
  if (!dAB)
    dAB = PeriodicCoulombSingleton::getGradHandler(P);

  SymmetricTensor<WorkFloatType, CORE_DIM> pair_stress = 0.0;

  {
    const auto& cross_table(P.getCrossDistTable(distTableIndex));

    for (int b = 0; b < NumElecs; ++b)
    {
      const auto& pair_separation = cross_table.distanceRowAt(b);
      const auto& disp_row = cross_table.getShiftRow(b);

      const WorkFloatType q = Qat[b];

      for (int a = 0; a < SetACount; ++a)
      {
        if (Vat[a] == nullptr)
          continue;

        const WorkFloatType r    = pair_separation[a];
        const PointVec& dr   = disp_row[a];
        const WorkFloatType inv_radius = 1.0 / r;

        WorkFloatType v(0.0), r_pot_deriv(0.0), d2v(0.0);
        v = Vat[a]->evaluateSpline(r, r_pot_deriv, d2v);

        const WorkFloatType vr_slope = (r_pot_deriv - v * inv_radius) * inv_radius;

        const WorkFloatType pair_charge = Zat[a] * q;

        for (int mu = 0; mu < CORE_DIM; ++mu)
          for (int nu = mu; nu < CORE_DIM; ++nu)
            pair_stress(mu, nu) += pair_charge * (dr[mu] * dr[nu] * inv_radius) * vr_slope;
      }
    }
  }

  {
    const FourierDensity& IonStruct(ion_particles_.getStructFactor());
    const FourierDensity& ElecStruct(P.getStructFactor());

    const std::vector<int>& shell_bounds = ion_particles_.getSystemCell().getKVectors().getShellOffsets();
    SymmetricTensor<WorkFloatType, CORE_DIM> lr_term_stress = 0.0;

    for (int i = 0; i < SpeciesATotal; i++)
    {
      SymmetricTensor<WorkFloatType, CORE_DIM> energy_sum = 0.0;
      for (int j = 0; j < SpeciesBTotal; j++)
      {
        energy_sum += ElecCharges[j] *
            dAB->evaluateVirialTensor(shell_bounds, IonStruct.density_real[i],
                                IonStruct.sk_density_imag[i], ElecStruct.density_real[j], ElecStruct.sk_density_imag[j]);
      }
      lr_term_stress += spec_charge[i] * energy_sum;
    }

    pair_stress += lr_term_stress;
  }

  {
    SymmetricTensor<WorkFloatType, CORE_DIM> k0_background_stress = 0.0;
    SymmetricTensor<WorkFloatType, CORE_DIM> short_k0        = dAB->evaluateShortRangeKzeroStrainDeriv();

    WorkFloatType v1(0.0);

    for (int s = 0; s < SpeciesATotal; ++s)
      v1 += IonCountPerSpecies[s] * spec_charge[s];
    for (int i = 0; i < NumElecs; ++i)
      k0_background_stress += (-0.5 * Qat[i] * v1) * short_k0;

    v1 = 0.0;
    for (int s = 0; s < SpeciesBTotal; ++s)
      v1 += ElecCountPerSpecies[s] * ElecCharges[s];
    for (int i = 0; i < SetACount; ++i)
      k0_background_stress += (-0.5 * Zat[i] * v1) * short_k0;

    pair_stress += k0_background_stress;
  }

  return pair_stress;
}

void PeriodicCrossCoulomb::computeStressComponent(ParticleSystem& P,
                                        const int mu,
                                        const int nu,
                                        TrialWF& psi,
                                        ValueType& direct_term,
                                        ValueType& basis_corr_term)
{
  (void)psi;
  basis_corr_term = ValueType(0.0);
  direct_term    = ValueType(computeStressTensor(P)(mu, nu));
}

void PeriodicCrossCoulomb::computeStressTensorTerms(ParticleSystem& P,
                                              TrialWF& psi,
                                              FullTensor<WorkFloatType, CORE_DIM>& direct_term,
                                              FullTensor<WorkFloatType, CORE_DIM>& basis_corr_term)
{
  (void)psi;
  basis_corr_term                                     = 0.0;
  const SymmetricTensor<WorkFloatType, CORE_DIM> pair_stress = computeStressTensor(P);
  for (int mu = 0; mu < CORE_DIM; ++mu)
    for (int nu = 0; nu < CORE_DIM; ++nu)
      direct_term(mu, nu) = pair_stress(mu, nu);
}

void PeriodicCrossCoulomb::registerResources(WorkspacePool& resource_bundle) const
{
  auto fresh_workspace = std::make_unique<PeriodicCrossBatchResource>();
  evalPerParticleConstEnergy(fresh_workspace->ion_const_terms, fresh_workspace->elec_const_terms);
  auto resource_slot = resource_bundle.registerWorkspace(std::move(fresh_workspace));
}

void PeriodicCrossCoulomb::borrowResource(WorkspacePool& resource_bundle,
                                   const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& o_head          = operator_batch.getDowncastHead<PeriodicCrossCoulomb>();
  o_head.batch_scratch_handle_ = resource_bundle.borrowWorkspace<PeriodicCrossBatchResource>();
}

void PeriodicCrossCoulomb::returnResource(WorkspacePool& resource_bundle,
                                   const RefListWithHead<HamiltonianTerm>& operator_batch) const
{
  auto& o_head = operator_batch.getDowncastHead<PeriodicCrossCoulomb>();
  resource_bundle.returnWorkspace(o_head.batch_scratch_handle_);
}

}
