

#include "PeriodicBreakupForce.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "Transport/MpiContext.h"
#include "MiscTools/TraceScopeLog.h"
#include "MathKernels/InvDetKernels.h"
#include "MathKernels/DenseMatOps.h"
#include "CoreData/XmlParamTable.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
PeriodicBreakupForce::PeriodicBreakupForce(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref, bool initial_call)
    : ForceContribution(ion_pset_ptr, electron_particle_ref),
      IonParticleSet(ion_pset_ptr),
      needs_initial_setup(initial_call),
      dist_intra_ID(ion_pset_ptr.attachDistTable(ion_pset_ptr)),
      elec_ion_ID(electron_particle_ref.attachDistTable(ion_pset_ptr))
{
  ScopeTracer PRE("PeriodicBreakupForce", "PeriodicBreakupForce");
  tally_label_  = "Chiesa_Force_Base_PBCAB";
  output_prefix_ = "FChiesaPBC";
  CutRadius            = 0.4;
  weight_pow           = 2;
  num_basis         = 4;
  ion_forces_         = 0.0;
  nuclear_repulsion_forces_ = 0.0;
  initSplit(electron_particle_ref);
  if (needs_initial_setup == true)
  {
    ion_pset_ptr.update();
    evaluateLongRange_AA();
    evaluateShortRange_AA();
    run_log() << "NucleiRepulsion Force" << std::endl;
    run_log() << nuclear_repulsion_forces_ << std::endl;
    needs_initial_setup = false;
  }
}

void PeriodicBreakupForce::initSplit(ParticleSystem& P)
{
  SpeciesRegistry& ionSpeciesSet(IonParticleSet.speciesRegistry());
  SpeciesRegistry& elecSpeciesSet(P.speciesRegistry());
  int IonChargeSlot = ionSpeciesSet.registerAttribute("charge_unit_set");
  int ElecChargeSlot = elecSpeciesSet.registerAttribute("charge_unit_set");
  SetACount                = IonParticleSet.particleCount();
  NumElecs                = P.particleCount();
  SpeciesATotal           = ionSpeciesSet.TotalCount;
  SpeciesBTotal           = elecSpeciesSet.TotalCount;
  Zat.resize(SetACount);
  spec_charge.resize(SpeciesATotal);
  Qat.resize(NumElecs);
  ElecCharges.resize(SpeciesBTotal);
  for (int species_idx = 0; species_idx < SpeciesATotal; species_idx++)
  {
    spec_charge[species_idx] = ionSpeciesSet(IonChargeSlot, species_idx);
  }
  for (int species_idx = 0; species_idx < SpeciesBTotal; species_idx++)
  {
    ElecCharges[species_idx] = elecSpeciesSet(ElecChargeSlot, species_idx);
  }
  for (int iat = 0; iat < SetACount; iat++)
    Zat[iat] = spec_charge[IonParticleSet.SpeciesIndex[iat]];
  for (int iat = 0; iat < NumElecs; iat++)
    Qat[iat] = ElecCharges[P.SpeciesIndex[iat]];
  dAB = PeriodicCoulombSingleton::getGradHandler(P);
}

void PeriodicBreakupForce::evaluateLongRange(ParticleSystem& P)
{
  std::vector<FixedVector<WorkFloatType, DIM>> per_ion_gradient(IonParticleSet.particleCount());
  for (int j = 0; j < SpeciesBTotal; j++)
  {
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
      per_ion_gradient[iat] = FixedVector<WorkFloatType, DIM>(0.0, 0.0, 0.0);
    dAB->valueAndGradient(IonParticleSet, P, j, Zat, per_ion_gradient);
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
    {
      ion_forces_[iat] += ElecCharges[j] * per_ion_gradient[iat];
    }
  }
}

void PeriodicBreakupForce::BuildBasisMatrix()
{
  BasisInv.resize(num_basis, num_basis);
  h.resize(num_basis);
  c.resize(num_basis);
  for (int k = 0; k < num_basis; k++)
  {
    h[k] = std::pow(CutRadius, (k + 2)) / static_cast<WorkFloatType>(k + 2);
    for (int j = 0; j < num_basis; j++)
    {
      BasisInv(k, j) = std::pow(CutRadius, (weight_pow + k + j + 3)) / static_cast<WorkFloatType>(weight_pow + k + j + 3);
    }
  }
  invert_square_matrix(BasisInv, false);
  DenseMatOps::matmul(BasisInv, h, c);
}

void PeriodicBreakupForce::evaluateShortRange(ParticleSystem& P)
{
  const auto& cross_table(P.getCrossDistTable(elec_ion_ID));
  for (size_t jat = 0; jat < NumElecs; ++jat)
  {
    const auto& pair_separation  = cross_table.distanceRowAt(jat);
    const auto& pair_displacements = cross_table.getShiftRow(jat);
    for (size_t iat = 0; iat < SetACount; ++iat)
    {
      const WorkFloatType r    = pair_separation[iat];
      const WorkFloatType inv_radius = WorkFloatType(1) / r;
      WorkFloatType g_f        = cutoff_filter(r);
      WorkFloatType V          = -dAB->shortDeriv(r, inv_radius);
      PointVec unit_disp       = inv_radius * pair_displacements[iat];
      ion_forces_[iat] += g_f * Zat[iat] * Qat[jat] * V * unit_disp;
    }
  }
}

void PeriodicBreakupForce::evaluateShortRange_AA()
{
  const auto& dist_intra(IonParticleSet.getSelfDistTable(dist_intra_ID));
  SeparationTable::SeparationRow pair_separation(SetACount);
  SeparationTable::ShiftRow pair_displacements(SetACount);
  for (size_t integer_part = 1; integer_part < SetACount; integer_part++)
  {
    dist_intra.fillSepRow(IonParticleSet, integer_part, pair_separation, pair_displacements, 0, integer_part);
    for (size_t other_part = 0; other_part < integer_part; ++other_part)
    {
      WorkFloatType V   = -dAB->shortDeriv(pair_separation[other_part], WorkFloatType(1) / pair_separation[other_part]);
      PointVec per_ion_gradient = -Zat[other_part] * Zat[integer_part] * V / pair_separation[other_part] * pair_displacements[other_part];
      nuclear_repulsion_forces_[integer_part] += per_ion_gradient;
      nuclear_repulsion_forces_[other_part] -= per_ion_gradient;
    }
  }
}

std::unique_ptr<HamiltonianTerm> PeriodicBreakupForce::makeReplica(ParticleSystem& qp) const
{
  return std::make_unique<PeriodicBreakupForce>(*this);
}

PeriodicBreakupForce::Result_t PeriodicBreakupForce::tally_walker_energies(ParticleSystem& P)
{
  ion_forces_ = 0.0;
  evaluateLongRange(P);
  evaluateShortRange(P);
  if (include_repulsion_ == true)
    ion_forces_ = ion_forces_ + nuclear_repulsion_forces_;
  return 0.0;
}

bool PeriodicBreakupForce::put(xmlNodePtr cur)
{
  std::string ion_ion_term_flag("yes");
  CoreAttributeSet attr;
  attr.add(output_prefix_, "name");
  attr.add(ion_ion_term_flag, "include_repulsion_");
  attr.put(cur);
  include_repulsion_ = (ion_ion_term_flag == "yes") || (ion_ion_term_flag == "true");
  run_log() << "ion_ion_term_flag = " << ion_ion_term_flag << std::endl;
  run_log() << "include_repulsion_=" << include_repulsion_ << std::endl;
  XmlParamTable basis_params;
  basis_params.add(CutRadius, "cut_radius");
  basis_params.add(num_basis, "nbasis");
  basis_params.add(weight_pow, "weight_exp");
  basis_params.put(cur);
  run_log() << "    PeriodicBreakupForce ParamValues" << std::endl;
  run_log() << "        PeriodicBreakupForce::CutRadius=" << CutRadius << std::endl;
  run_log() << "        PeriodicBreakupForce::num_basis=" << num_basis << std::endl;
  run_log() << "        PeriodicBreakupForce::weight_pow=" << weight_pow << std::endl;
  BuildBasisMatrix();
  return true;
}

void PeriodicBreakupForce::declareObservableSlots(PropertyRecord& plist, PooledValues& estimator_buffer)
{
  property_slot_ = plist.add(tally_label_.c_str());
  appendForceObservables(plist);
}

void PeriodicBreakupForce::evaluateLongRange_AA()
{
  std::vector<FixedVector<WorkFloatType, DIM>> per_ion_gradient(IonParticleSet.particleCount());
  for (int species2 = 0; species2 < SpeciesATotal; species2++)
  {
    WorkFloatType Z2 = spec_charge[species2];
    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
      per_ion_gradient[iat] = FixedVector<WorkFloatType, DIM>(0.0);
    dAB->valueAndGradient(IonParticleSet, IonParticleSet, species2, Zat, per_ion_gradient);

    for (int iat = 0; iat < per_ion_gradient.size(); iat++)
    {
      nuclear_repulsion_forces_[iat] += Z2 * per_ion_gradient[iat];
    }
  }
}

PeriodicBreakupForce::Result_t PeriodicBreakupForce::cutoff_filter(WorkFloatType r)
{
  if (r >= CutRadius) {
    return 1.0;
  }
{
    WorkFloatType g_q = 0.0;
    for (int q = 0; q < num_basis; q++)
    {
      g_q += c[q] * std::pow(r, weight_pow + q + 1);
    }

    return g_q;
  }
}
}
