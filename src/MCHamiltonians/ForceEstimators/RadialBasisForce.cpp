

#include "RadialBasisForce.h"
#include "SpatialSets/Distances/SeparationTable.h"
#include "Transport/MpiContext.h"
#include "MiscTools/TraceScopeLog.h"
#include "MathKernels/InvDetKernels.h"
#include "MathKernels/DenseMatOps.h"
#include "CoreData/XmlParamTable.h"
#include "CoreData/AttributeCollection.h"

namespace simlib
{
RadialBasisForce::RadialBasisForce(ParticleSystem& ion_pset_ptr, ParticleSystem& electron_particle_ref)
    : ForceContribution(ion_pset_ptr, electron_particle_ref), dist_intra_ID(ion_pset_ptr.attachDistTable(ion_pset_ptr)), elec_ion_ID(electron_particle_ref.attachDistTable(ion_pset_ptr))
{
  ScopeTracer PRE("RadialBasisForce", "RadialBasisForce");
  tally_label_  = "Ceperley_Force_Base";
  output_prefix_ = "HFCep";
  CutRadius    = 0.4;
  weight_pow   = 2;
  num_basis = 4;
  ion_forces_ = 0.0;
  ion_pset_ptr.update();
  evaluate_NuclearRepulsion(nuclear_repulsion_forces_);
}

void RadialBasisForce::evaluate_NuclearRepulsion(ParticleSystem::ParticleCoordList& force_option) const
{
  force_option = 0.0;
  const auto& dist_intra(ion_set_.getSelfDistTable(dist_intra_ID));
  SeparationTable::SeparationRow pair_separation(num_ions_);
  SeparationTable::ShiftRow pair_displacements(num_ions_);
  const ParticleRealList* restrict Zat = ion_set_.Z.head_ptr();
  for (size_t integer_part = 1; integer_part < num_ions_; integer_part++)
  {
    dist_intra.fillSepRow(ion_set_, integer_part, pair_separation, pair_displacements, 0, integer_part);
    for (size_t other_part = 0; other_part < integer_part; ++other_part)
    {
      WorkFloatType inv_radius = 1.0 / pair_separation[other_part];
      WorkFloatType inv_cube_charge = Zat[other_part] * Zat[integer_part] * inv_radius * inv_radius * inv_radius;
      force_option[other_part] += inv_cube_charge * pair_displacements[other_part];
      force_option[integer_part] -= inv_cube_charge * pair_displacements[other_part];
    }
  }
}

void RadialBasisForce::BuildBasisMatrix()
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

RadialBasisForce::Result_t RadialBasisForce::tally_walker_energies(ParticleSystem& P)
{
  if (include_repulsion_ == true)
    ion_forces_ = nuclear_repulsion_forces_;
  else
    ion_forces_ = 0.0;
  const auto& cross_table                   = P.getCrossDistTable(elec_ion_ID);
  const ParticleRealList* restrict Zat = ion_set_.Z.head_ptr();
  const ParticleRealList* restrict Qat = P.Z.head_ptr();
  for (int jat = 0; jat < electron_total_; jat++)
  {
    const auto& pair_separation  = cross_table.distanceRowAt(jat);
    const auto& pair_displacements = cross_table.getShiftRow(jat);
    for (int iat = 0; iat < num_ions_; iat++)
    {
      WorkFloatType r       = pair_separation[iat];
      WorkFloatType charge_over_r3 = Qat[jat] * Zat[iat] / (r * r * r);
      if (r >= CutRadius)
      {
        ion_forces_[iat] += charge_over_r3 * pair_displacements[iat];
      }
      else
      {
        WorkFloatType g_q = 0.0;
        for (int q = 0; q < num_basis; q++)
        {
          g_q += c[q] * std::pow(r, weight_pow + q + 1);
        }
        g_q *= charge_over_r3;
        ion_forces_[iat] += g_q * pair_displacements[iat];
      }
    }
  }
  return 0.0;
}

bool RadialBasisForce::put(xmlNodePtr cur)
{
  std::string ion_ion_term_flag("yes");
  CoreAttributeSet attr;
  attr.add(output_prefix_, "name");
  attr.add(ion_ion_term_flag, "include_repulsion_");
  attr.put(cur);
  include_repulsion_ = (ion_ion_term_flag == "yes") || (ion_ion_term_flag == "true");
  run_log() << "ion_ion_term_flag = " << ion_ion_term_flag << std::endl;
  run_log() << "include_repulsion_=" << include_repulsion_ << std::endl;
  run_log() << "is_first_eval_= " << is_first_eval_ << std::endl;
  XmlParamTable basis_params;
  basis_params.add(CutRadius, "cut_radius");
  basis_params.add(num_basis, "nbasis");
  basis_params.add(weight_pow, "weight_exp");
  basis_params.put(cur);
  run_log() << "    RadialBasisForce ParamValues" << std::endl;
  run_log() << "        RadialBasisForce::CutRadius=" << CutRadius << std::endl;
  run_log() << "        RadialBasisForce::num_basis=" << num_basis << std::endl;
  run_log() << "        RadialBasisForce::weight_pow=" << weight_pow << std::endl;
  BuildBasisMatrix();
  return true;
}

std::unique_ptr<HamiltonianTerm> RadialBasisForce::makeReplica(ParticleSystem& qp) const
{
  return std::make_unique<RadialBasisForce>(*this);
}
}
