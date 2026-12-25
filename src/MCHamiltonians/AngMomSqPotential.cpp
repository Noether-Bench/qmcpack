

#include "SpatialSets/ParticleSystem.h"
#include "Distances/SeparationTable.h"
#include "AngMomSqPotential.h"
#include "MiscTools/IterHelpers.h"

namespace simlib
{
AngMomSqPotential::AngMomSqPotential(const ParticleSystem& ion_pset_ptr, ParticleSystem& els) : IonSetRef(ion_pset_ptr)
{
  setEnergyTerm(POT_ENERGY_DOMAIN);
  twoBodyParticleClass(ion_pset_ptr, els);
  IonCount      = ion_pset_ptr.particleCount();
  distTableIndex = els.attachDistTable(ion_pset_ptr);
  size_t ns    = ion_pset_ptr.speciesRegistry().particleCount();
  RadialSet.resize(ns);
  PP.resize(IonCount, nullptr);
}

void AngMomSqPotential::add(int speciesOrdinal, std::unique_ptr<AngMomRadialPotential>&& short_pot)
{
  for (int iat = 0; iat < PP.size(); iat++)
    if (IonSetRef.SpeciesIndex[iat] == speciesOrdinal)
      PP[iat] = short_pot.get();
  RadialSet[speciesOrdinal] = std::move(short_pot);
}


AngMomSqPotential::Result_t AngMomSqPotential::tally_walker_energies(TrialWF& psi, ParticleSystem& P)
{
  TrialWF::SecondDerivVector D2;
  psi.computeHessian(P, D2);
  const size_t N = P.particleCount();
  for (size_t n = 0; n < N; n++)
  {
    const auto& gn = P.G[n];
    auto& D2n      = D2[n];
    for (size_t i = 0; i < DIM; i++)
      for (size_t j = 0; j < DIM; j++)
        D2n(i, j) += gn[i] * gn[j];
  }

  const auto& dist_table_ref(P.getCrossDistTable(distTableIndex));
  stored_value_             = 0.0;
  for (size_t iel = 0; iel < N; ++iel)
  {
    const auto Le    = P.L[iel];
    const auto& ge   = P.G[iel];
    const auto& D2e  = D2[iel];
    const auto& pair_separation = dist_table_ref.distanceRowAt(iel);
    const auto& ion_displ = dist_table_ref.getShiftRow(iel);
    Result_t energy_sum    = 0.0;
    for (size_t iat = 0; iat < IonCount; ++iat)
    {
      WorkFloatType r = pair_separation[iat];
      if (PP[iat] != nullptr && r < PP[iat]->cut_radius)
      {
        PointVec rv = ion_displ[iat];
        WorkFloatType v = -r * r * std::real(Le);
        for (int i = 0; i < DIM; ++i)
          v += -r * r * std::real(ge[i] * ge[i]) - 2 * rv[i] * std::real(ge[i]);
        for (int i = 0; i < DIM; ++i)
          for (int j = 0; j < DIM; ++j)
            v += rv[i] * std::real(D2e(i, j)) * rv[j];
        energy_sum += v * PP[iat]->tally_walker_energies(pair_separation[iat]);
      }
    }
    stored_value_ += energy_sum;
  }
  return stored_value_;
}


std::pair<AngMomSqPotential::SpatialTensor, AngMomSqPotential::PointVec> AngMomSqPotential::evaluateDiffDrift(ParticleSystem& P, int iel)
{
  PointVec K = 0.0;
  SpatialTensor D;
  D.setDiagonal(1.0);

  const auto& dist_table_ref(P.getCrossDistTable(distTableIndex));
  const auto& ion_distances     = dist_table_ref.distanceRowAt(iel);
  const auto& move_offsets = dist_table_ref.getShiftRow(iel);

  for (int iat = 0; iat < IonCount; iat++)
  {
    AngMomRadialPotential* short_pot = PP[iat];
    if (short_pot == nullptr)
      continue;
    WorkFloatType r = ion_distances[iat];
    if (r < short_pot->cut_radius)
    {
      PointVec rv   = -1 * move_offsets[iat];
      WorkFloatType vL2 = short_pot->tally_walker_energies(r);
      K += 2 * rv * vL2;
      for (int i = 0; i < DIM; ++i)
        D(i, i) += 2 * vL2 * r * r;
      for (int i = 0; i < DIM; ++i)
        for (int j = 0; j < DIM; ++j)
          D(i, j) -= 2 * vL2 * rv[i] * rv[j];
    }
  }
  return {D, K};
}


AngMomSqPotential::SpatialTensor AngMomSqPotential::evaluateDiffusion(ParticleSystem& P, int iel)
{
  SpatialTensor D;
  D.setDiagonal(1.0);

  const auto& dist_table_ref(P.getCrossDistTable(distTableIndex));

  for (int iat = 0; iat < IonCount; iat++)
  {
    AngMomRadialPotential* short_pot = PP[iat];
    if (short_pot == nullptr)
      continue;
    WorkFloatType r = dist_table_ref.getTempSeparations()[iat];
    if (r < short_pot->cut_radius)
    {
      PointVec rv   = dist_table_ref.getTempShifts()[iat];
      WorkFloatType vL2 = short_pot->tally_walker_energies(r);
      for (int i = 0; i < DIM; ++i)
        D(i, i) += 2 * vL2 * r * r;
      for (int i = 0; i < DIM; ++i)
        for (int j = 0; j < DIM; ++j)
          D(i, j) -= 2 * vL2 * rv[i] * rv[j];
    }
  }
  return D;
}


std::unique_ptr<HamiltonianTerm> AngMomSqPotential::makeReplica(ParticleSystem& qp, TrialWF& psi) const
{
  std::unique_ptr<AngMomSqPotential> copied_instance = std::make_unique<AngMomSqPotential>(IonSetRef, qp);
  for (int ig = 0; ig < RadialSet.size(); ++ig)
  {
    if (RadialSet[ig])
    {
      copied_instance->add(ig, std::unique_ptr<AngMomRadialPotential>(RadialSet[ig]->makeReplica()));
    }
  }
  return copied_instance;
}

}
