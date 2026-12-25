

#include "SoaCuspPatch.h"
#include "RadialSplineBasisSet.h"

namespace simlib
{
SoaCuspPatch::SoaCuspPatch(ParticleSystem& ion_pset_ptr, ParticleSystem& els, size_t orbitals_in_set)
    : distTableIndex(els.attachDistTable(ion_pset_ptr)), MaxOrbitalCount(orbitals_in_set)
{
  CenterTotal = ion_pset_ptr.particleCount();
  TargetTotal = els.particleCount();
  AtomicBasisList.resize(CenterTotal);
  myVDL.resize(5, MaxOrbitalCount);
}

SoaCuspPatch::SoaCuspPatch(const SoaCuspPatch& a) = default;

void SoaCuspPatch::add(int center_index, std::unique_ptr<COT> aos)
{
  assert(MaxOrbitalCount == aos->getOrbitalSpan() && "All the centers should support the same number of orbitals!");
  AtomicBasisList[center_index].reset(aos.release());
}

inline void SoaCuspPatch::evaluateVdl(const ParticleSystem& P, int iat, VDLVector& vgl)
{
  assert(MaxOrbitalCount >= vgl.size());
  myVDL = 0.0;

  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);
  for (int c = 0; c < CenterTotal; c++)
    if (AtomicBasisList[c])
      AtomicBasisList[c]->evaluate_vdl(pair_separation[c], pair_displacements[c], myVDL[0], myVDL[1], myVDL[2], myVDL[3], myVDL[4]);

  {
    const auto value_in  = myVDL[0];
    const auto grad_x_in = myVDL[1];
    const auto grad_y_in = myVDL[2];
    const auto grad_z_in = myVDL[3];
    const auto lap_in  = myVDL[4];
    auto potential_out       = vgl.data(0);
    auto grad_x_out      = vgl.data(1);
    auto grad_y_out      = vgl.data(2);
    auto grad_z_out      = vgl.data(3);
    auto lap_out       = vgl.data(4);
    for (size_t i = 0; i < vgl.size(); ++i)
    {
      potential_out[i] += value_in[i];
      grad_x_out[i] += grad_x_in[i];
      grad_y_out[i] += grad_y_in[i];
      grad_z_out[i] += grad_z_in[i];
      lap_out[i] += lap_in[i];
    }
  }
}

void SoaCuspPatch::evaluate_vdl(const ParticleSystem& P,
                                     int iat,
                                     OrbitalValues& psi,
                                     OrbitalGradients& grad_psi,
                                     OrbitalValues& laplacian_psi)
{
  assert(MaxOrbitalCount >= psi.size());
  myVDL = 0.0;

  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);
  for (int c = 0; c < CenterTotal; c++)
    if (AtomicBasisList[c])
      AtomicBasisList[c]->evaluate_vdl(pair_separation[c], pair_displacements[c], myVDL[0], myVDL[1], myVDL[2], myVDL[3], myVDL[4]);

  const auto value_in  = myVDL[0];
  const auto grad_x_in = myVDL[1];
  const auto grad_y_in = myVDL[2];
  const auto grad_z_in = myVDL[3];
  const auto lap_in  = myVDL[4];
  for (size_t i = 0; i < psi.size(); ++i)
  {
    psi[i] += value_in[i];
    grad_psi[i][0] += grad_x_in[i];
    grad_psi[i][1] += grad_y_in[i];
    grad_psi[i][2] += grad_z_in[i];
    laplacian_psi[i] += lap_in[i];
  }
}

void SoaCuspPatch::evaluate_vdl(const ParticleSystem& P,
                                     int iat,
                                     int idx,
                                     OrbitalValueTable& psi,
                                     OrbitalGradTable& grad_psi,
                                     OrbitalValueTable& laplacian_psi)
{
  assert(MaxOrbitalCount >= psi.cols());
  myVDL = 0.0;

  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);
  const auto& pair_displacements   = (P.getActiveParticle() == iat) ? dist_table_ref.getTempShifts() : dist_table_ref.getShiftRow(iat);
  for (int c = 0; c < CenterTotal; c++)
    if (AtomicBasisList[c])
      AtomicBasisList[c]->evaluate_vdl(pair_separation[c], pair_displacements[c], myVDL[0], myVDL[1], myVDL[2], myVDL[3], myVDL[4]);

  const auto value_in  = myVDL[0];
  const auto grad_x_in = myVDL[1];
  const auto grad_y_in = myVDL[2];
  const auto grad_z_in = myVDL[3];
  const auto lap_in  = myVDL[4];
  for (size_t i = 0; i < psi.cols(); ++i)
  {
    psi[idx][i] += value_in[i];
    grad_psi[idx][i][0] += grad_x_in[i];
    grad_psi[idx][i][1] += grad_y_in[i];
    grad_psi[idx][i][2] += grad_z_in[i];
    laplacian_psi[idx][i] += lap_in[i];
  }
}

void SoaCuspPatch::sumPairValues(const ParticleSystem& P, int iat, OrbitalValues& psi)
{
  assert(MaxOrbitalCount >= psi.size());
  ValueType* scratch_values = myVDL[0];

  std::fill_n(scratch_values, myVDL.size(), 0.0);

  const auto& dist_table_ref = P.getCrossDistTable(distTableIndex);
  const auto& pair_separation    = (P.getActiveParticle() == iat) ? dist_table_ref.getTempSeparations() : dist_table_ref.distanceRowAt(iat);

  for (int c = 0; c < CenterTotal; c++)
    if (AtomicBasisList[c])
      AtomicBasisList[c]->tally_walker_energies(pair_separation[c], scratch_values);

  {
    const auto value_in = myVDL[0];
    for (size_t i = 0; i < psi.size(); ++i)
      psi[i] += value_in[i];
  }
}

}
